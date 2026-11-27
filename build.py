"""Build public/index.html: embeds data/curated_predictions.csv into src/index.html.

Run:  python build.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
ASPECTS = ['food', 'service', 'ambience', 'price']

df = pd.read_csv(ROOT / 'data' / 'curated_predictions.csv', encoding='utf-8-sig')
# The source file stores the en dash of "Mixed ID–EN" as a broken byte.
df['detected_language'] = df['detected_language'].str.replace(r'Mixed ID.EN', 'Mixed ID–EN', regex=True)

rows = []
for r in df.itertuples(index=False):
    item = {
        'id': r.review_id, 'outlet': r.outlet, 'text': r.review_text,
        'rating': None if pd.isna(r.review_rating) else int(r.review_rating),
        'lang': r.detected_language, 'flag': bool(r.review_required),
        'status': r.processing_status,
    }
    for a in ASPECTS:
        item[a] = getattr(r, f'{a}_sentiment')
        ev = getattr(r, f'{a}_evidence')
        item[a + '_ev'] = '' if pd.isna(ev) else str(ev)
        sc = getattr(r, f'{a}_mention_score')
        item[a + '_m'] = None if pd.isna(sc) else round(float(sc), 3)
    rows.append(item)

payload = json.dumps(rows, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
src = (ROOT / 'src' / 'index.html').read_text(encoding='utf-8')
assert '/*__DATA__*/[]' in src
out = ROOT / 'public' / 'index.html'
out.parent.mkdir(exist_ok=True)
out.write_text(src.replace('/*__DATA__*/[]', payload), encoding='utf-8')
print(f'{len(rows)} reviews -> {out} ({out.stat().st_size / 1024:.0f} KB)')
