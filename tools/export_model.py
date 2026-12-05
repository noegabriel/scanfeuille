"""Packs DocShadow (MIT, ICCV 2023, https://github.com/CXH-Research/DocShadow-SD7K) for the browser.

Input : docshadow_sd7k.onnx (fp32, 120 MB) from https://github.com/fabio-sim/DocShadow-ONNX-TensorRT/releases
Output: models/docshadow_fp32.skel, docshadow_fp16.skel   the serialized ONNX models (float32 / float16)
                                                         with the big weight tensors cut out
        models/docshadow.q8     those tensors, int8 per-output-channel, shared by both (~30 MB)
        models/docshadow.json   layout used by the worker to rebuild a full model in memory

The input shape is fixed to 1×3×512×384 (480×352 page + 16 px reflect padding; landscape pages are
transposed). The network is size-sensitive: its pyramid wants sides that are multiples of 128 — at
544×416 it leaves dark shadows in place, at 512×384 it removes them. The graph is pre-optimized offline
(ORT "basic": constant folding, 10k → 2.7k nodes) and shipped with its weights inline, which makes the
WebGPU session start several times faster.
Weight-only int8 measured at ~47 dB PSNR vs fp32 on real photos (visually identical); compute stays fp32.
Usage: python3 tools/export_model.py /path/to/docshadow_sd7k.onnx
"""
import json, os, sys, tempfile
import numpy as np
import onnx
from onnx import numpy_helper

src = sys.argv[1]
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
import onnxruntime as ort
from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed, make_input_shape_fixed
tmp0 = tempfile.mkdtemp()
m0 = onnx.load(src)
make_input_shape_fixed(m0.graph, 'image', [1, 3, 512, 384])
onnx.save(m0, os.path.join(tmp0, 'fixed.onnx'))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
so.optimized_model_filepath = os.path.join(tmp0, 'opt.onnx')
ort.InferenceSession(os.path.join(tmp0, 'fixed.onnx'), so, providers=['CPUExecutionProvider'])
m = onnx.load(os.path.join(tmp0, 'opt.onnx'))
# Work around an onnxruntime-web WebGPU bug: the 3×3 convolution 9 → 64 channels (trans_high.model.0) comes out
# wrong. Pad its input with zero channels up to a multiple of 4 (and its weights with zeros): same maths, and the
# WebGPU kernel then computes it correctly (checked against the CPU result in the browser).
inits = {t.name: t for t in m.graph.initializer}
for i, n in enumerate(list(m.graph.node)):
    if n.op_type != 'Conv' or n.input[1] not in inits:
        continue
    w = numpy_helper.to_array(inits[n.input[1]])
    group = next((a.i for a in n.attribute if a.name == 'group'), 1)
    if group != 1 or w.shape[0] < 64 or w.shape[1] % 4 == 0:
        continue
    extra = 4 - w.shape[1] % 4
    w2 = np.concatenate([w, np.zeros((w.shape[0], extra) + w.shape[2:], np.float32)], axis=1)
    inits[n.input[1]].CopyFrom(numpy_helper.from_array(w2, n.input[1]))
    pads_name, padded = n.name + '_chpad_pads', n.name + '_chpad_out'
    m.graph.initializer.append(numpy_helper.from_array(np.array([0, 0, 0, 0, 0, extra, 0, 0], np.int64), pads_name))
    pad = onnx.helper.make_node('Pad', [n.input[0], pads_name], [padded], mode='constant', name=n.name + '_chpad')
    n.input[0] = padded
    m.graph.node.insert(list(m.graph.node).index(n), pad)
    print('channel-padded conv', n.name, w.shape, '->', w2.shape)

# Keep only the opset domains actually used (ORT lists every domain it knows).
used = {n.domain for n in m.graph.node}
keep = [o for o in m.opset_import if o.domain in used or o.domain in ('', 'ai.onnx')]
del m.opset_import[:]
m.opset_import.extend(keep)

# Two variants of the same network:
#   fp32 — CPU (WASM) and GPUs without 16-bit float support,
#   fp16 — GPUs with WebGPU "shader-f16" (all iPhones): half the memory, which matters because iOS Safari
#          kills a tab that uses too much (the page reloads with "a problem repeatedly occurred").
#          Measured 73–76 dB PSNR vs fp32. Resize stays fp32 (its scales input must be float).
from onnxconverter_common import float16
m16 = float16.convert_float_to_float16(m, keep_io_types=True, op_block_list=['Resize'])

# Serialize each variant (weights inline), then cut the big weight tensors out of the byte stream.
# The browser re-inserts them (dequantized from one shared int8 file) at the same offsets: protobuf length
# prefixes stay valid, and ORT gets a plain single-buffer model (≈3× faster to start than external data).
blob = bytearray()
tensors = {}           # name → {src, rows, cols}: int8 per output channel + float32 scales
def align():
    while len(blob) % 4: blob.append(0)
for t in m.graph.initializer:
    if t.data_type != onnx.TensorProto.FLOAT or len(t.dims) < 2:
        continue
    a = numpy_helper.to_array(t).astype(np.float32)
    if a.size < 1024:
        continue
    r = a.reshape(a.shape[0], -1)
    scale = np.abs(r).max(1) / 127
    scale[scale == 0] = 1
    q = np.clip(np.round(r / scale[:, None]), -127, 127).astype(np.int8)
    align()
    tensors[t.name] = {'src': len(blob), 'rows': int(r.shape[0]), 'cols': int(r.shape[1])}
    blob += scale.astype(np.float32).tobytes()
    blob += q.tobytes()

def cut(model, dtype):
    full = model.SerializeToString()
    skeleton, segments, pos = bytearray(), [], 0
    for t in model.graph.initializer:
        if t.name not in tensors:
            continue
        raw = numpy_helper.to_array(t).astype(dtype).tobytes()
        at = full.find(raw, pos)
        if at < 0:
            raise SystemExit(f'tensor {t.name} not found in serialized model')
        segments.append({'k': 'c', 'src': len(skeleton), 'len': at - pos})
        skeleton += full[pos:at]
        segments.append({'k': 'q', 't': t.name})
        pos = at + len(raw)
    segments.append({'k': 'c', 'src': len(skeleton), 'len': len(full) - pos})
    skeleton += full[pos:]
    return full, skeleton, segments

os.makedirs(out_dir, exist_ok=True)
for old in os.listdir(out_dir):
    os.remove(os.path.join(out_dir, old))
layout = {'q8': len(blob), 'tensors': tensors}
for name, model, dtype in (('fp32', m, np.float32), ('fp16', m16, np.float16)):
    full, skeleton, segments = cut(model, dtype)
    if os.environ.get('DUMP_DIR'): open(os.path.join(os.environ['DUMP_DIR'], f'docshadow_{name}.onnx'), 'wb').write(full)
    open(os.path.join(out_dir, f'docshadow_{name}.skel'), 'wb').write(skeleton)
    layout[name] = {'bytes': len(full), 'skel': len(skeleton), 'segments': segments}
    print(name, 'model', len(full), 'skeleton', len(skeleton))
open(os.path.join(out_dir, 'docshadow.q8'), 'wb').write(blob)
json.dump(layout, open(os.path.join(out_dir, 'docshadow.json'), 'w'))
print('int8 weights', len(blob), 'tensors', len(tensors))
