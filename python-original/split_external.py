"""Move ONNX weights into external data chunks under Vercel's 100 MB per-file limit.

Chunk names follow transformers.js: model_quantized.onnx_data, model_quantized.onnx_data_1, ...
Usage: .venv/Scripts/python split_external.py slim/fp16 slim/fp16-split
"""
import shutil
import sys
from pathlib import Path

import onnx
from onnx import numpy_helper
from onnx.external_data_helper import set_external_data

LIMIT = 95_000_000  # bytes per chunk, safely under 100 MB
BASE = 'model_quantized.onnx'

src_root, dst_root = Path(sys.argv[1]), Path(sys.argv[2])
for model_dir in sorted(p for p in src_root.iterdir() if p.is_dir()):
    out = dst_root / model_dir.name
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(model_dir, out, ignore=shutil.ignore_patterns('*.onnx'))
    m = onnx.load(model_dir / 'onnx' / BASE)
    tensors = sorted((t for t in m.graph.initializer), key=lambda t: -len(t.raw_data or numpy_helper.to_array(t).tobytes()))
    chunks = []  # list of [name, bytearray]
    for t in tensors:
        raw = t.raw_data or numpy_helper.to_array(t).tobytes()
        if len(raw) < 1024:
            continue
        target = next((c for c in chunks if len(c[1]) + len(raw) <= LIMIT), None)
        if target is None:
            target = [BASE + '_data' + ('' if not chunks else f'_{len(chunks)}'), bytearray()]
            chunks.append(target)
        offset = len(target[1])
        target[1].extend(raw)
        if not t.raw_data:
            t.raw_data = raw
            for f in ('float_data', 'int32_data', 'int64_data', 'double_data', 'uint64_data'):
                t.ClearField(f)
        set_external_data(t, location=target[0], offset=offset, length=len(raw))
        t.ClearField('raw_data')
        t.data_location = onnx.TensorProto.EXTERNAL
    for name, data in chunks:
        (out / 'onnx' / name).write_bytes(data)
    onnx.save(m, out / 'onnx' / BASE)
    sizes = ', '.join(f'{n} {len(d) / 1e6:.1f} MB' for n, d in chunks)
    print(model_dir.name, f'graph {(out / "onnx" / BASE).stat().st_size / 1e6:.1f} MB;', sizes)
