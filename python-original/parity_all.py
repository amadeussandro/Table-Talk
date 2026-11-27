"""Run the original pipeline on all 80 demo reviews with a given model folder and compare with saved labels.

Usage: .venv/Scripts/python parity_all.py [models_dir]   (default: models)
"""
import sys
import time
from pathlib import Path

import pandas as pd

import inference

ROOT = Path(__file__).parent
models_dir = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'models')
inference.ROOT = models_dir.parent if models_dir.name == 'models' else None
if inference.ROOT is None:
    # Analyzer reads ROOT / 'models/<name>'; point it at a folder that contains a 'models' link.
    tmp = ROOT / '_parity_root'
    tmp.mkdir(exist_ok=True)
    link = tmp / 'models'
    if link.exists():
        shutil = __import__('shutil'); shutil.rmtree(link) if link.is_dir() and not link.is_symlink() else link.unlink()
    __import__('shutil').copytree(models_dir, link)
    inference.ROOT = tmp

df = pd.read_csv(ROOT.parent / 'data' / 'curated_predictions.csv', encoding='utf-8-sig')
t0 = time.perf_counter()
model = inference.Analyzer()
load = time.perf_counter() - t0
same = total = 0
t0 = time.perf_counter()
for row in df.itertuples(index=False):
    pred = model.predict(row.review_text)
    for a in inference.ASPECTS:
        total += 1
        ok = pred.get(f'{a}_sentiment') == getattr(row, f'{a}_sentiment')
        same += ok
        if not ok:
            print('DIFF', row.review_id, a, 'saved=', getattr(row, f'{a}_sentiment'), 'now=', pred.get(f'{a}_sentiment'))
print(f'{models_dir.name}: {same}/{total} labels match · load {load:.1f}s · infer {time.perf_counter() - t0:.1f}s')
