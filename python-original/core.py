from __future__ import annotations
import hashlib
import io
import re
import unicodedata
from functools import lru_cache
import pandas as pd
from lingua import Language, LanguageDetectorBuilder

ASPECTS = ['food', 'service', 'ambience', 'price']
LABELS = ['Positive', 'Negative', 'Neutral', 'Not Mentioned']
MODEL_VERSION = 'clause-two-stage-v4'

def clean_text(value):
    if pd.isna(value):
        return ''
    text = unicodedata.normalize('NFC', str(value))
    return re.sub(r'\s+', ' ', ''.join(c for c in text if not unicodedata.category(c).startswith('C') or c.isspace())).strip()

@lru_cache(maxsize=1)
def detector():
    return LanguageDetectorBuilder.from_languages(Language.INDONESIAN, Language.MALAY, Language.ENGLISH, Language.FRENCH, Language.GERMAN, Language.SPANISH, Language.ITALIAN, Language.DUTCH, Language.PORTUGUESE, Language.CHINESE, Language.JAPANESE, Language.KOREAN, Language.ARABIC, Language.THAI, Language.RUSSIAN, Language.VIETNAMESE).build()

@lru_cache(maxsize=5000)
def language(text):
    if len(re.findall(r'[^\W\d_]+', text)) < 3:
        return 'Unsupported/Unclear'
    words = set(re.findall(r'[^\W\d_]+', text.casefold()))
    # Supplement statistical LID for short code-mixed slang, not sentiment prediction.
    id_cues = words & set('enak banget makanannya pelayannya harganya nyaman ga gak nggak tapi tempatnya foodnya mahal murah pelayanan'.split())
    en_cues = words & set('the was were is are but service food staff price very and terrible good'.split())
    if len(id_cues) >= 2 and len(en_cues) >= 2:
        return 'Mixed ID–EN'
    found = detector().detect_multiple_languages_of(text)
    totals = {}
    for item in found:
        totals[item.language] = totals.get(item.language, 0) + item.word_count
    if totals.get(Language.INDONESIAN, 0) >= 2 and totals.get(Language.ENGLISH, 0) >= 2:
        return 'Mixed ID–EN'
    scores = detector().compute_language_confidence_values(text)
    if not scores or scores[0].value < .45:
        return 'Unsupported/Unclear'
    top = scores[0].language
    if top in (Language.INDONESIAN, Language.MALAY):
        return 'Indonesian'
    if top == Language.ENGLISH:
        return 'English'
    return 'Unsupported/Unclear'

def read_csv(source):
    raw = source.read() if hasattr(source, 'read') else open(source, 'rb').read()
    if len(raw) > 10_000_000:
        raise ValueError('File maksimal 10 MB.')
    if not raw.strip():
        raise ValueError('File kosong. Upload CSV yang memiliki header dan review.')
    for encoding in ['utf-8-sig', 'cp1252']:
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=None, engine='python')
            if df.empty:
                raise ValueError('CSV tidak memiliki baris review.')
            if len(df) > 10000:
                raise ValueError('Maksimal 10.000 baris per file.')
            return df
        except UnicodeDecodeError:
            continue
        except pd.errors.ParserError as exc:
            raise ValueError('CSV tidak terbaca. Periksa delimiter dan tanda kutip.') from exc
    raise ValueError('Encoding tidak didukung. Simpan CSV sebagai UTF-8.')

def prepare(df, text_col='review_text', outlet_col='name', rating_col='review_rating'):
    if text_col not in df:
        raise ValueError('Kolom review tidak ditemukan.')
    out = pd.DataFrame({'review_text': df[text_col].map(clean_text)})
    out['source_row'] = range(2, len(df) + 2)
    out['review_id'] = [f'R{i:05d}' for i in out.source_row - 1]
    out['outlet'] = df[outlet_col].fillna('Unknown').astype(str) if outlet_col in df else 'Unknown'
    out['review_rating'] = pd.to_numeric(df[rating_col], errors='coerce') if rating_col in df else float('nan')
    out.loc[~out.review_rating.between(1, 5), 'review_rating'] = float('nan')
    out['text_hash'] = out.review_text.map(lambda x: hashlib.sha256(x.casefold().encode()).hexdigest())
    out['exclusion_reason'] = ''
    short = out.review_text.str.findall(r'[^\W\d_]+').str.len() < 3
    out.loc[short, 'exclusion_reason'] = 'Fewer than 3 words'
    out.loc[out.duplicated('text_hash') & ~short, 'exclusion_reason'] = 'Duplicate text'
    excluded = out[out.exclusion_reason != ''].copy()
    kept = out[out.exclusion_reason == ''].drop(columns='exclusion_reason').copy()
    kept['detected_language'] = kept.review_text.map(language)
    return kept.reset_index(drop=True), excluded

def stratified_sample(df, n):
    # Round-robin shuffled strata preserves small languages/ratings/outlets too.
    groups = [g.sample(frac=1, random_state=42) for _, g in df.groupby(['outlet', 'detected_language', 'review_rating'], dropna=False)]
    indices = [g.index[i] for i in range(max(map(len, groups), default=0)) for g in groups if i < len(g)]
    return df.loc[indices[:n]].copy()

def export_csv(df):
    # Guard spreadsheet formula execution in user-supplied cells.
    result = df.copy()
    for col in result.select_dtypes(include=['object', 'str']).columns:
        result[col] = result[col].map(lambda x: "'" + x if isinstance(x, str) and x.lstrip().startswith(('=', '+', '-', '@')) else x)
    return result.to_csv(index=False).encode('utf-8-sig')
