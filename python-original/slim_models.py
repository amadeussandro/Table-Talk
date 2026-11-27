"""Make smaller copies of the two Horizon-Labs ONNX models for the web app.

Variant fp16: MatMul weights stored as float16 with a Cast back to float32 (compute stays fp32).
Variant int8: dynamic per-channel int8 quantization of the MatMul weights.
Output: slim/<variant>/<model>/onnx/model_quantized.onnx (+ tokenizer/config copies).
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).parent
MODELS = ['multilingual-zeroshot-small', 'multilingual-sentiment-small']
EXTRA = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']


def to_fp16(src, dst):
    m = onnx.load(src)
    inits = {i.name: i for i in m.graph.initializer}
    matmul_weights = {n.input[1] for n in m.graph.node if n.op_type == 'MatMul' and n.input[1] in inits}
    new_nodes = []
    for name in matmul_weights:
        init = inits[name]
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init).astype(np.float16)
        init.CopyFrom(numpy_helper.from_array(arr, name + '_fp16'))
        new_nodes.append(helper.make_node('Cast', [name + '_fp16'], [name], to=TensorProto.FLOAT, name=name + '_cast'))
    nodes = new_nodes + list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    onnx.save(m, dst)


def to_int8(src, dst):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(src, dst, op_types_to_quantize=['MatMul'], per_channel=True, weight_type=QuantType.QInt8)


if __name__ == '__main__':
    variant = sys.argv[1]
    for name in MODELS:
        src = ROOT / 'models' / name
        out = ROOT / 'slim' / variant / name
        (out / 'onnx').mkdir(parents=True, exist_ok=True)
        for f in EXTRA:
            shutil.copy(src / f, out / f)
        dst = out / 'onnx' / 'model_quantized.onnx'
        (to_fp16 if variant == 'fp16' else to_int8)(str(src / 'onnx' / 'model_quantized.onnx'), str(dst))
        print(variant, name, f'{dst.stat().st_size / 1e6:.1f} MB')
