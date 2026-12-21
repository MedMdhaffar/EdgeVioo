"""Export the original XDVio MIX2 VGGish embedding network to static ONNX."""

import argparse
from collections import Counter
import hashlib
import importlib.util
from pathlib import Path
import tempfile

import onnx
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[2]
REFERENCE = PROJECT / 'models/original/XDVioOriginalModel'
CHECKPOINT = 'video_features/models/vggish/hub/checkpoints/vggish-10086976.pth'
CHECKPOINT_SHA256 = '10086976245803799d9194e9a73d9b6c1549c71d1b80106f5cade5608a561f4b'
MODEL_PATH = PROJECT / 'models/onnx/vggish_b1.onnx'
INPUT_SHAPE = (1, 1, 96, 64)
OUTPUT_SHAPE = (1, 128)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_original_module(root):
    path = Path(root) / 'features.py'
    spec = importlib.util.spec_from_file_location('edgevio_original_audio', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checkpoint = Path(root) / CHECKPOINT
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError(f'Unexpected VGGish checkpoint checksum: {checkpoint}')
    module.VGGISH_WEIGHTS = checkpoint
    return module


class VGGishEmbedding(nn.Module):
    """Expose the original convolutional and embedding modules for deployment."""

    def __init__(self, original):
        super().__init__()
        self.features = original.features
        self.embeddings = original.embeddings
        self.eval()

    def forward(self, log_mel):
        values = self.features(log_mel)
        values = values.transpose(1, 3).transpose(1, 2).contiguous()
        return self.embeddings(values.flatten(start_dim=1))


def inspect_graph(path):
    graph = onnx.load(path)
    onnx.checker.check_model(graph, full_check=True)
    graph = onnx.shape_inference.infer_shapes(graph, strict_mode=True)
    if [(item.domain, item.version) for item in graph.opset_import] != [('', 11)]:
        raise ValueError('Expected standard ONNX opset 11')
    for bindings, name, shape in ((graph.graph.input, 'log_mel', INPUT_SHAPE),
                                  (graph.graph.output, 'audio_features', OUTPUT_SHAPE)):
        if len(bindings) != 1:
            raise ValueError('Expected exactly one input and one output')
        binding = bindings[0]
        tensor = binding.type.tensor_type
        actual_shape = tuple(dim.dim_value for dim in tensor.shape.dim)
        if (binding.name, tensor.elem_type, actual_shape) != (name, onnx.TensorProto.FLOAT, shape):
            raise ValueError(f'Unexpected binding: {binding}')
    if any(t.data_type != onnx.TensorProto.FLOAT or t.data_location == onnx.TensorProto.EXTERNAL
           for t in graph.graph.initializer):
        raise ValueError('Expected embedded FP32 initializers')
    if any(node.domain not in ('', 'ai.onnx') for node in graph.graph.node):
        raise ValueError('Unexpected custom operator')
    return dict(ir_version=graph.ir_version, opset=11, bytes=Path(path).stat().st_size,
                operators=dict(Counter(node.op_type for node in graph.graph.node)),
                initializer_count=len(graph.graph.initializer))


def export_model(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        candidate = Path(directory) / path.name
        with torch.inference_mode():
            torch.onnx.export(model, torch.zeros(INPUT_SHAPE, dtype=torch.float32), str(candidate),
                              input_names=['log_mel'], output_names=['audio_features'],
                              opset_version=11, dynamo=False, external_data=False)
        info = inspect_graph(candidate)
        candidate.replace(path)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE)
    parser.add_argument('--output', type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    torch.set_num_threads(4)
    original = load_original_module(args.reference_root).make_vggish()
    model = VGGishEmbedding(original)
    count = sum(parameter.numel() for parameter in model.parameters())
    print(f'Parameters: {count:,}; FP32: {count*4:,} bytes; FP16: {count*2:,} bytes', flush=True)
    print(export_model(model, args.output), flush=True)
    print(f'Exported {args.output}', flush=True)


if __name__ == '__main__':
    main()
