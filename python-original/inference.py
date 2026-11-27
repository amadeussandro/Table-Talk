import os
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import onnxruntime as ort
from transformers import AutoTokenizer
from core import ASPECTS, LABELS, MODEL_VERSION, clean_text, language

ROOT = Path(__file__).parent
MODEL_ID = 'Horizon-Labs/multilingual-zeroshot-small'
VERSION = MODEL_VERSION
TOPICS = {'food': 'food and drinks', 'service': 'staff and customer service', 'ambience': 'atmosphere and surroundings', 'price': 'prices and value for money'}
MENTION_TOPICS = {
    'food': ['food and drinks'],
    'service': ['staff and customer service'],
    'ambience': ['atmosphere and surroundings', 'comfort of the place', 'smoking', 'cigarette smoke', 'noise levels'],
    'price': ['prices'],
}

class Analyzer:
    def __init__(self):
        folder = ROOT / 'models/multilingual-zeroshot-small'
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 2)
        self.model = ort.InferenceSession(str(folder / 'onnx/model_quantized.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
        self.sentiment = ort.InferenceSession(str(ROOT / 'models/multilingual-sentiment-small/onnx/model_quantized.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
        self.sentiment_tokenizer = AutoTokenizer.from_pretrained(ROOT / 'models/multilingual-sentiment-small', local_files_only=True)
        self.entailment = 1

    def probabilities(self, session, texts, pairs=None):
        chunks = []
        tokenizer = self.tokenizer if session is self.model else self.sentiment_tokenizer
        for i in range(0, len(texts), 8):
            batch = tokenizer(texts[i:i+8], None if pairs is None else pairs[i:i+8], padding=True, truncation=True, max_length=448, return_tensors='np')
            inputs = {item.name: np.asarray(batch[item.name], dtype=np.int64) for item in session.get_inputs()}
            logits = session.run(None, inputs)[0]
            exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
            chunks.append(exp / exp.sum(axis=-1, keepdims=True))
        return np.concatenate(chunks)

    def predict(self, text):
        text = clean_text(text)
        lang = language(text)
        base = {'detected_language': lang, 'model_id': MODEL_ID, 'sentiment_model_id': 'Horizon-Labs/multilingual-sentiment-small', 'model_version': VERSION}
        if len(text.split()) < 3:
            return {**base, 'processing_status': 'Skipped: fewer than 3 words'}
        if lang == 'Unsupported/Unclear':
            return {**base, 'processing_status': 'Skipped: language unsupported or uncertain'}
        # Expand contrast abbreviations before segmentation; preserve original
        # review_text in the dataset and never assign sentiment from a keyword.
        normalized = re.sub(r'\b(?:tp|tpi)\b', 'tapi', text, flags=re.I)
        base['input_normalization'] = 'tp/tpi expanded to tapi' if normalized != text else 'None'
        text = normalized
        # Explicitly limit paired input; report this instead of silently discarding text.
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        truncated = len(ids) > 350
        if truncated:
            text = self.tokenizer.decode(ids[:350], skip_special_tokens=True)
        clauses = [c.strip(' ,') for c in re.split(r'[;.!?\n]+|\b(?:but|however|although|and|tetapi|tapi|namun|dan)\b|,(?=\s*(?:I\b|we\b|they\b|the staff|the service|pelayan|harga|tempat|makan))', text, flags=re.I) if len(c.strip(' ,')) >= 4]
        if not clauses:
            clauses = [text]
        limited = len(clauses) > 16
        clauses = clauses[:16]
        flat_topics = [t for topics in MENTION_TOPICS.values() for t in topics]
        hypotheses = [f'This text discusses {topic}.' for _ in clauses for topic in flat_topics]
        raw_mentions = self.probabilities(self.model, [c for c in clauses for _ in flat_topics], hypotheses)[:, 1].reshape(len(clauses), len(flat_topics))
        mentions = np.zeros((len(clauses), 4))
        offset = 0
        for i, topics in enumerate(MENTION_TOPICS.values()):
            mentions[:, i] = raw_mentions[:, offset:offset+len(topics)].max(axis=1)
            offset += len(topics)
        sentiments = self.probabilities(self.sentiment, clauses)
        review_required = False
        for i, aspect in enumerate(ASPECTS):
            selected = np.flatnonzero(mentions[:, i] >= .25)
            base[f'{aspect}_mention_score'] = round(float(mentions[:, i].max()), 4)
            if not len(selected):
                base[f'{aspect}_sentiment'] = 'Not Mentioned'
                base[f'{aspect}_evidence'] = ''
                continue
            # Explicit evaluative clauses carry the polarity; background facts should
            # not wash out a clear complaint/praise. Keep all-neutral mentions neutral.
            opinionated = [j for j in selected if np.argmax(sentiments[j]) != 1 and sentiments[j].max() >= .6]
            scored = opinionated or list(selected)
            scores = np.average(sentiments[scored], axis=0, weights=mentions[scored, i])
            base[f'{aspect}_sentiment'] = ['Negative', 'Neutral', 'Positive'][int(np.argmax(scores))]
            base[f'{aspect}_score'] = round(float(scores.max()), 4)
            base[f'{aspect}_evidence'] = ' | '.join(clauses[j] for j in scored)
            polar = {int(np.argmax(sentiments[j])) for j in selected if sentiments[j].max() >= .5}
            if 0 in polar and 2 in polar:
                review_required = True
        base['review_required'] = review_required
        base['processing_status'] = 'Processed' + (' (first 350 tokens)' if truncated else '') + (' (first 16 clauses)' if limited else '')
        return base

    def analyze(self, df, progress=None):
        rows = []
        start = time.perf_counter()
        for i, (_, row) in enumerate(df.iterrows()):
            rows.append({**row.to_dict(), **self.predict(row.review_text)})
            if progress:
                progress((i+1)/len(df))
        result = pd.DataFrame(rows)
        return result, time.perf_counter() - start
