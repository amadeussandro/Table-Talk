"""Re-run the original Python inference on chosen demo reviews and print per-aspect labels.

Usage: .venv/Scripts/python parity.py R01076 R01097 ...
"""
import sys
from pathlib import Path

import pandas as pd

from inference import Analyzer, ASPECTS

ids = sys.argv[1:]
df = pd.read_csv(Path(__file__).parent.parent / 'data' / 'curated_predictions.csv', encoding='utf-8-sig').set_index('review_id')
model = Analyzer()
for rid in ids:
    row = df.loc[rid]
    pred = model.predict(row.review_text)
    now = [pred.get(f'{a}_sentiment') for a in ASPECTS]
    saved = [row[f'{a}_sentiment'] for a in ASPECTS]
    scores = [pred.get(f'{a}_mention_score') for a in ASPECTS]
    print(rid, 'rerun=', now, 'saved=', saved, 'mention=', scores, pred.get('detected_language'))
