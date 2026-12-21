"""Extract the pinned MIX2 checkpoint without a PyTorch runtime on the Nano."""
import hashlib
import io
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / 'models/original/XDVioOriginalModel'
OUTPUT = ROOT / 'models/extracted/hlc_online.npz'
LAYERS = ('conv1d1', 'conv1d2', 'approximator.0', 'approximator.2')
SHAPES = {}
for name, channels in zip(LAYERS + ('conv1d_approximator',),
                          [(512,1152,1), (128,512,1), (64,128,1), (32,64,1), (1,32,5)]):
    SHAPES[name + '.weight'] = channels
    SHAPES[name + '.bias'] = channels[:1]


class Metadata(pickle.Unpickler):
    """Interpret only storage references and tensor descriptors in this archive."""
    def find_class(self, module, name):
        allowed = {
            ('collections', 'OrderedDict'): OrderedDict,
            ('torch', 'FloatStorage'): 'fp32',
            ('torch._utils', '_rebuild_tensor_v2'): lambda s, off, dims, stride, *_:
                (s, off, dims, stride),
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError('Unsupported checkpoint symbol')
        return allowed[module, name]

    def persistent_load(self, pid):
        kind, dtype, key, device, count = pid
        if kind != 'storage' or dtype != 'fp32':
            raise ValueError('Expected float storage')
        return key, count


def extract():
    path = REF / 'ckpt/wsanodet_mix2.pkl'
    raw = path.read_bytes()
    expected = next(line.split()[0] for line in
                    (ROOT / 'configs/reference.sha256').read_text().splitlines()
                    if line.endswith('  ' + str(path.relative_to(ROOT))))
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Unexpected checkpoint digest')
    weights = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        state = Metadata(io.BytesIO(archive.read('archive/data.pkl'))).load()
        for name, shape in SHAPES.items():
            (key, count), offset, dims, stride = state[name]
            if dims != shape or offset != 0 or count != np.prod(shape):
                raise ValueError('Unexpected tensor layout for ' + name)
            a = np.frombuffer(archive.read('archive/data/' + key), '<f4').reshape(shape)
            if tuple(s // 4 for s in a.strides) != stride or not np.isfinite(a).all():
                raise ValueError('Invalid strides or values for ' + name)
            weights[name] = a
    return weights


def online_scores(weights, inputs):
    """Compute causal scores for [crop, time, 1152] in evaluation mode."""
    if inputs.ndim != 3 or inputs.shape[2] != 1152 or not inputs.size:
        raise ValueError('Expected nonempty [crop,time,1152]')
    x = inputs.astype(np.float32, copy=False)
    for layer in LAYERS:
        kernel = weights[layer + '.weight'][:, :, 0]
        x = np.maximum(x @ kernel.T + weights[layer + '.bias'], 0)
    padded = np.pad(x, ((0, 0), (4, 0), (0, 0)), 'constant')
    kernel = weights['conv1d_approximator.weight'][0]
    logits = np.full(x.shape[:2], weights['conv1d_approximator.bias'][0], np.float32)
    for i in range(5):
        logits += padded[:, i:i+x.shape[1], :] @ kernel[:, i]
    return (1 / (1 + np.exp(-logits))).mean(axis=0)


if __name__ == '__main__':
    weights = extract()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(OUTPUT), **weights)
    with np.load(str(OUTPUT), allow_pickle=False) as saved:
        for name, value in weights.items():
            np.testing.assert_array_equal(saved[name], value)
    print('Saved {} tensors, {} parameters to {}'.format(
        len(weights), sum(w.size for w in weights.values()), OUTPUT))
