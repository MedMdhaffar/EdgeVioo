"""Export fixed RGB-I3D opset-11 graphs with static padding constants."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import tempfile

import onnx
import onnxruntime as ort
import torch

from tools.export.i3d_rgb import PROJECT, SOURCE, RGBI3D, load_original, strict_fp32


def fold_pool_padding(graph):
    """Use native 3D pooling pads for nonnegative activations and static sizes."""
    inferred = onnx.shape_inference.infer_shapes(graph)
    shapes = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
              for v in (*inferred.graph.input, *inferred.graph.value_info)}
    producers = {output: node for node in graph.graph.node for output in node.output}
    constants = {t.name: onnx.numpy_helper.to_array(t) for t in graph.graph.initializer
                 if t.data_type != onnx.TensorProto.FLOAT or not t.dims}

    @lru_cache(maxsize=None)
    def nonnegative(name):
        node = producers[name]
        if node.op_type == 'Relu':
            return True
        if node.op_type == 'Pad':
            return constants[node.input[2]].item() == 0 and nonnegative(node.input[0])
        return node.op_type in ('Concat', 'MaxPool') and all(nonnegative(x) for x in node.input)

    removed = set()
    for pool in graph.graph.node:
        if pool.op_type != 'MaxPool':
            continue
        pad = producers[pool.input[0]]
        assert pad.op_type == 'Pad' and nonnegative(pad.input[0])
        assert constants[pad.input[2]].item() == 0
        pads = constants[pad.input[1]].tolist()
        assert len(pads) == 10 and pads[:2] == pads[5:7] == [0, 0]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in pool.attribute}
        assert attrs['pads'] == [0] * 6 and attrs['dilations'] == [1] * 3
        sizes = shapes[pad.input[0]][2:]
        for size, before, after, kernel, stride in zip(sizes, pads[2:5], pads[7:], attrs['kernel_shape'], attrs['strides']):
            assert size > 0 and before < kernel and after < kernel
            assert (size + before + after - kernel) % stride == 0
        pool.input[0] = pad.input[0]
        for attribute in pool.attribute:
            if attribute.name == 'pads':
                attribute.ints[:] = pads[2:5] + pads[7:]
            if attribute.name == 'ceil_mode':
                attribute.i = 0
        removed.add(pad.name)
    nodes = [node for node in graph.graph.node if node.name not in removed]
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input}
    initializers = [t for t in graph.graph.initializer if t.name in used]
    del graph.graph.initializer[:]
    graph.graph.initializer.extend(initializers)
    del graph.graph.value_info[:]
    return onnx.shape_inference.infer_shapes(graph)


def export_model(model, batch, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (batch, 3, 16, 224, 224)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        raw = Path(directory) / 'raw.onnx'
        folded = Path(directory) / 'folded.onnx'
        with torch.inference_mode():
            torch.onnx.export(model, torch.zeros(shape), str(raw), input_names=['rgb_clip'],
                              output_names=['rgb_features'], opset_version=11,
                              dynamo=False, external_data=False)
        # Basic optimization folds constant padding expressions using standard ONNX ops.
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(folded)
        options.intra_op_num_threads = 2
        ort.InferenceSession(str(raw), sess_options=options, providers=['CPUExecutionProvider'])
        graph = onnx.load(folded)
        # ORT may add unused domain imports. Keep only the standard opset.
        if any(node.domain not in ('', 'ai.onnx') for node in graph.graph.node):
            raise ValueError('Unexpected nonstandard operator after constant folding')
        del graph.opset_import[:]
        graph.opset_import.append(onnx.helper.make_opsetid('', 11))
        graph = fold_pool_padding(graph)
        onnx.checker.check_model(graph, full_check=True)
        for binding, expected, name in ((graph.graph.input[0], shape, 'rgb_clip'),
                                        (graph.graph.output[0], (batch, 1024), 'rgb_features')):
            tensor = binding.type.tensor_type
            assert binding.name == name and tensor.elem_type == onnx.TensorProto.FLOAT
            assert tuple(d.dim_value for d in tensor.shape.dim) == expected
        assert len(graph.graph.input) == len(graph.graph.output) == 1
        assert all(t.data_location != onnx.TensorProto.EXTERNAL for t in graph.graph.initializer)
        assert all(t.data_type in (onnx.TensorProto.FLOAT, onnx.TensorProto.INT64) for t in graph.graph.initializer)
        assert all(node.op_type != 'Pad' for node in graph.graph.node)
        onnx.save(graph, path)
        print(path, path.stat().st_size, dict(Counter(n.op_type for n in graph.graph.node)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=PROJECT / 'models/onnx')
    parser.add_argument('--batch', type=int, choices=[1, 5], nargs='+', default=[1, 5])
    args = parser.parse_args()
    strict_fp32()
    torch.set_num_threads(4)
    model = RGBI3D(load_original(args.source))
    for batch in args.batch:
        export_model(model, batch, args.output / f'i3d_rgb_b{batch}.onnx')


if __name__ == '__main__':
    main()
