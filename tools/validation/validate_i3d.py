"""Generate paired reference tensors, validate ONNX and benchmark CUDA I3D."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import onnxruntime as ort
import torch

from tools.export.i3d_rgb import (PROJECT, REFERENCE, SOURCE, CROP_NAMES, RGBI3D,
                                  crop_geometry, load_original, preprocess, strict_fp32)

TARGET = 1e-5
DEFAULT_VIDEO = Path('/home/mohamed/tutorés/XDVioDet/XDVioOriginalModel') / Path(json.loads((REFERENCE / 'five_crop_results/manifest.json').read_text())['source']).name


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compare(actual, expected):
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f'Invalid comparison: {a.shape}, {b.shape}')
    diff = np.abs(a - b)
    a, b = a.reshape(-1, 1024), b.reshape(-1, 1024)
    cosine = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                rmse=float(np.sqrt(np.mean(diff ** 2))), min_cosine=float(cosine.min()),
                worst_index=list(map(int, np.unravel_index(diff.argmax(), diff.shape))),
                passed=bool(diff.max() <= TARGET))


def original_preprocess(frames):
    # Execute only the two original preprocessing functions, avoiding audio imports.
    tree = ast.parse((REFERENCE / 'run_five_crop_inference.py').read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ('resize_short_side', 'five_crops')]
    namespace = dict(np=np, cv2=cv2, RESIZE_SHORT_SIDE=256, CROP_SIZE=224)
    exec(compile(tree, 'original_preprocessing', 'exec'), namespace)
    crops = [namespace['five_crops'](cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)) for frame in frames]
    return torch.from_numpy(np.stack(crops, axis=2)).float().mul_(2.0 / 255.0).sub_(1.0)


def snippets(video):
    with tempfile.TemporaryDirectory() as directory:
        normalized = Path(directory) / '24fps.mkv'
        subprocess.run([str(Path(sys.executable).with_name('ffmpeg')), '-hide_banner', '-loglevel', 'error',
                        '-y', '-i', str(video), '-map', '0:v:0', '-vf', 'fps=24', '-an',
                        '-c:v', 'ffv1', str(normalized)], check=True)
        capture = cv2.VideoCapture(str(normalized))
        try:
            pending = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                pending.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if len(pending) == 17:
                    yield np.stack(pending[:16])
                    pending = pending[16:]
        finally:
            capture.release()


def save_array(directory, name, array):
    array = np.ascontiguousarray(array, dtype=np.uint8 if name == 'frames_rgb' else '<f4')
    np.save(directory / f'{name}.npy', array)
    array.tofile(directory / f'{name}.bin')
    assert np.array_equal(np.fromfile(directory / f'{name}.bin', dtype=array.dtype).reshape(array.shape), array)
    return dict(shape=list(array.shape), dtype=array.dtype.str, bytes=array.nbytes)


def benchmark(operation, warmup, iterations):
    torch.cuda.empty_cache()
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iterations):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return dict(mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), warmup=warmup, iterations=iterations)


def runtime(batch, clip, expected, model_dir):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_dir / f'i3d_rgb_b{batch}.onnx'), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    assert session.get_inputs()[0].shape == [batch, 3, 16, 224, 224]
    assert session.get_outputs()[0].shape == [batch, 1024]
    actual = np.concatenate([session.run(['rgb_features'], {'rgb_clip': x.numpy()})[0]
                             for x in clip.split(batch)])
    return actual, compare(actual, expected)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--video', type=Path, default=DEFAULT_VIDEO)
    parser.add_argument('--output', type=Path, default=PROJECT / 'data/reference/i3d')
    parser.add_argument('--model-dir', type=Path, default=PROJECT / 'models/onnx')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--historical', action='store_true', help='Compare every snippet against saved historical arrays')
    parser.add_argument('--batch', type=int, nargs='+', choices=[1, 5], default=[1, 5])
    args = parser.parse_args()
    strict_fp32()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    original = load_original(args.source)
    model = RGBI3D(original)
    total = sum(p.numel() for p in original.parameters())
    retained = sum(p.numel() for p in model.parameters())
    report = dict(target=TARGET, torch=torch.__version__, cuda=torch.version.cuda, opencv=cv2.__version__,
                  onnxruntime=ort.__version__, device=args.device, video_name=args.video.name,
                  video_sha256=sha256(args.video), ffmpeg_version=subprocess.check_output([str(Path(sys.executable).with_name('ffmpeg')), '-version'], text=True).splitlines()[0], checkpoint_sha256=sha256(args.source / 'models/i3d/checkpoints/i3d_rgb.pt'),
                  parameters=dict(total=total, retained=retained, excluded=total-retained,
                                  fp32_bytes=retained*4, fp16_bytes=retained*2),
                  comparisons={}, benchmarks={})
    stream = snippets(args.video)
    frames = next(stream)
    clip = preprocess(frames)
    original_clip = original_preprocess(frames)
    assert torch.equal(clip, original_clip)
    original = original.to(args.device)
    expected = original(original_clip.to(args.device), features=True).cpu().numpy()
    del original
    model = model.to(args.device)
    device_clip = clip.to(args.device)
    batch = model(device_clip).cpu().numpy()
    sequential = np.concatenate([model(x).cpu().numpy() for x in device_clip.split(1)])
    report['comparisons']['wrapper_vs_original'] = compare(batch, expected)
    report['comparisons']['sequential_vs_batched'] = compare(sequential, expected)
    h, w, coords = crop_geometry(*frames.shape[1:3])
    report.update(fps=24, snippet_index=0, frame_indices=list(range(16)), crop_order=CROP_NAMES,
                  resized_height=h, resized_width=w, crop_yx=coords, normalization='float32(x) * (2.0 / 255.0) - 1.0',
                  interpolation='OpenCV INTER_LINEAR uint8', layout='NCTHW, C contiguous, little endian',
                  arrays={name: save_array(args.output, name, array) for name, array in
                          [('frames_rgb', frames), ('input_b1', clip[:1].numpy()), ('input_b5', clip.numpy()),
                           ('output_b1', sequential[:1]), ('output_b5', expected)]})
    print('Reference and PyTorch comparisons:', report['comparisons'], flush=True)
    if args.device == 'cuda':
        report['gpu'] = torch.cuda.get_device_name()
        for name, operation in [('batch1', lambda: model(device_clip[:1])),
                                ('sequential5', lambda: [model(x) for x in device_clip.split(1)]),
                                ('batch5', lambda: model(device_clip))]:
            report['benchmarks'][name] = benchmark(operation, args.warmup, args.iterations)
            print(name, report['benchmarks'][name], flush=True)
    if args.historical:
        saved = np.stack([np.load(REFERENCE / 'five_crop_results' / f'rgb_{i}.npy') for i in range(5)])
        if args.device == 'cuda':
            # Diagnostic only. All acceptance comparisons and benchmarks use strict FP32.
            torch.backends.cudnn.allow_tf32 = True
            relaxed = model(device_clip).cpu().numpy()
            strict_fp32()
            report['historical_tf32_diagnostic'] = compare(relaxed, saved[:, 0])
            report['historical_first_strict'] = compare(expected, saved[:, 0])
            print('Historical TF32 diagnostic:', report['historical_tf32_diagnostic'], flush=True)
        historical = [expected]
        for index, raw in enumerate(stream, 1):
            historical.append(model(preprocess(raw).to(args.device)).cpu().numpy())
            if index % 10 == 0:
                print('Historical snippets:', index + 1, flush=True)
        actual = np.stack(historical, axis=1)
        report['historical_snippets'] = actual.shape[1]
        if actual.shape == saved.shape:
            report['comparisons']['historical'] = compare(actual, saved)
            report['historical_per_crop'] = {name: compare(actual[i], saved[i]) for i, name in enumerate(CROP_NAMES)}
        else:
            report['historical_shape_mismatch'] = [list(actual.shape), list(saved.shape)]
    stream.close()
    del model, device_clip
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    outputs = {}
    for size in args.batch:
        outputs[size], metrics = runtime(size, clip, sequential if size == 1 else expected, args.model_dir)
        report['comparisons'][f'onnx_b{size}'] = metrics
        print(f'ONNX batch {size}:', metrics, flush=True)
    if len(outputs) == 2:
        report['comparisons']['onnx_sequential_vs_batched'] = compare(outputs[1], outputs[5])
    (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    files = sorted(args.output.glob('*.npy')) + sorted(args.output.glob('*.bin')) + [args.output / 'manifest.json']
    files += [args.model_dir / f'i3d_rgb_b{size}.onnx' for size in args.batch]
    (args.output / 'SHA256SUMS').write_text(''.join(f'{sha256(path)}  {os.path.relpath(path.resolve(), PROJECT)}\n' for path in files))
    print(json.dumps(report, indent=2), flush=True)
    return 0 if all(check['passed'] for check in report['comparisons'].values()) and 'historical_shape_mismatch' not in report else 1


if __name__ == '__main__':
    raise SystemExit(main())
