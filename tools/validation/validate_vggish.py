"""Validate the 63 aligned VGGish snippets and generate C++ reference fixtures."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

from tools.export.export_vggish_onnx import (
    CHECKPOINT_SHA256, MODEL_PATH, PROJECT, REFERENCE, VGGishEmbedding,
    inspect_graph, load_original_module, sha256,
)
from tools.export.hlc_online import HLCOnline, load_checkpoint
from tools.validation.validate_hlc import stream, scores

TARGET = 1e-5
VIDEO_NAME = 'Abuse_City.of.God.2002___00-37-20_00-38-02_label_B5-0-0.mp4'
DEFAULT_VIDEO = Path.home() / 'tutorés/XDVioDet/XDVioOriginalModel' / VIDEO_NAME
DEFAULT_OUTPUT = PROJECT / 'data/reference/vggish'


def compare(actual, expected):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f'Invalid comparison: {actual.shape}, {expected.shape}')
    error = np.abs(actual - expected)
    x, y = actual.reshape(len(actual), -1), expected.reshape(len(expected), -1)
    norm = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    cosine = np.divide((x*y).sum(axis=1), norm, out=np.zeros_like(norm), where=norm != 0)
    cosine[np.all(x == y, axis=1)] = 1.0
    return dict(max_abs=float(error.max()), mean_abs=float(error.mean()),
                rmse=float(np.sqrt(np.mean(error**2))), min_cosine=float(cosine.min()),
                mean_cosine=float(cosine.mean()),
                worst_index=list(map(int, np.unravel_index(error.argmax(), error.shape))),
                passed=bool(error.max() <= TARGET))


def waveform_windows(waveform, timestamps):
    windows = np.zeros((len(timestamps), 15600), dtype=np.float32)
    for index, timestamp in enumerate(timestamps):
        end = int(round(float(timestamp) * 16000 / 1000.0))
        start = end - 15600
        lo, hi = max(0, start), min(waveform.size, end)
        if hi > lo:
            windows[index, lo-start:hi-start] = waveform[lo:hi]
    return windows


def preprocess(original, video, timestamps):
    waveform = original.decode_audio(video)
    windows = waveform_windows(waveform, timestamps)
    mel = original.load_mel_features_module()
    examples = np.asarray([mel.log_mel_spectrogram(
        window, audio_sample_rate=16000, log_offset=0.01,
        window_length_secs=0.025, hop_length_secs=0.010, num_mel_bins=64,
        lower_edge_hertz=125.0, upper_edge_hertz=7500.0)
        for window in windows], dtype=np.float32)
    historical_frontend = original.aligned_log_mel(waveform, timestamps)
    if not np.array_equal(examples, historical_frontend):
        raise ValueError('Window reconstruction differs from original aligned_log_mel')
    return waveform, windows, np.ascontiguousarray(examples[:, None])


@torch.inference_mode()
def infer(model, inputs, device, batch=1):
    return np.concatenate([model(torch.from_numpy(inputs[i:i+batch]).to(device)).cpu().numpy()
                           for i in range(0, len(inputs), batch)])


@torch.inference_mode()
def benchmark(model, example, warmup, iterations):
    example = torch.from_numpy(example).cuda()
    torch.cuda.empty_cache()
    for _ in range(warmup):
        model(example)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iterations):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        model(example)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return dict(warmup=warmup, iterations=iterations, mean_ms=float(np.mean(times)),
                median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def run_ort_cpu(path, inputs):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    return np.concatenate([session.run(['audio_features'], {'log_mel': patch[None]})[0]
                           for patch in inputs])


def run_ort_cuda(path, inputs):
    # Keep ORT's CUDA runtime separate from PyTorch's CUDA runtime. A provider
    # initialization failure or native crash must not lose the CPU results.
    worker = """
import json
import sys
import numpy as np
import onnxruntime as ort
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
session = ort.InferenceSession(sys.argv[1], sess_options=options,
    providers=[('CUDAExecutionProvider', {'use_tf32': '0'}), 'CPUExecutionProvider'])
provider = session.get_provider_options().get('CUDAExecutionProvider')
if provider is None or provider.get('use_tf32') != '0':
    raise RuntimeError('CUDA provider missing or TF32 could not be disabled')
inputs = np.load(sys.argv[2])
outputs = np.concatenate([session.run(['audio_features'], {'log_mel': patch[None]})[0]
                          for patch in inputs])
np.save(sys.argv[3], outputs)
print(json.dumps(provider))
"""
    with tempfile.TemporaryDirectory() as directory:
        input_path = Path(directory) / 'input.npy'
        output_path = Path(directory) / 'output.npy'
        np.save(input_path, inputs)
        env = os.environ.copy()
        conda_lib = Path(sys.executable).resolve().parent.parent / 'lib'
        env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, (str(conda_lib), env.get('LD_LIBRARY_PATH'))))
        result = subprocess.run([sys.executable, '-X', 'faulthandler', '-c', worker, str(path.resolve()),
                                 str(input_path), str(output_path)], env=env, capture_output=True,
                                text=True, timeout=180)
        if result.returncode:
            raise RuntimeError(f'ORT CUDA subprocess exit {result.returncode}: {result.stderr[-3000:]}')
        return np.load(output_path), json.loads(result.stdout.splitlines()[-1])


def save_array(output, name, array):
    array = np.ascontiguousarray(array, dtype='<f4')
    np.save(output / f'{name}.npy', array)
    array.tofile(output / f'{name}.bin')
    if not np.array_equal(np.fromfile(output / f'{name}.bin', dtype='<f4').reshape(array.shape), array):
        raise ValueError(f'Binary verification failed: {name}')
    return dict(shape=list(array.shape), dtype=array.dtype.str, bytes=array.nbytes)


@torch.inference_mode()
def causal_check(root, audio_features):
    """Check existing HLC with saved RGB and newly generated audio only."""
    model = HLCOnline.from_state_dict(load_checkpoint(root / 'ckpt/wsanodet_mix2.pkl'))
    reference = root / 'five_crop_results'
    saved = np.load(reference / 'video_model_input_5crop.npy')
    expected = np.load(reference / 'online_snippet_scores.npy')
    fresh = saved.copy()
    fresh[:, :, 1024:] = audio_features[None]
    baseline = scores(stream(model, torch.from_numpy(saved))).numpy()
    fused = torch.from_numpy(fresh)
    predicted = scores(stream(model, fused)).numpy()
    complete = scores(model.full_sequence(fused)).numpy()
    reset = scores(stream(model, fused)).numpy()
    return dict(saved_input_vs_historical=compare(baseline, expected),
                fresh_audio_vs_historical=compare(predicted, expected),
                fresh_audio_vs_saved_input=compare(predicted, baseline),
                fresh_stream_vs_full=compare(predicted, complete),
                fresh_reset_replay=compare(reset, predicted),
                startup_fresh_vs_saved_input=compare(predicted[:4], baseline[:4]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE)
    parser.add_argument('--video', type=Path, default=DEFAULT_VIDEO)
    parser.add_argument('--onnx', type=Path, default=MODEL_PATH)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--ffmpeg', type=Path, default=Path(sys.executable).with_name('ffmpeg'))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=20)
    args = parser.parse_args()
    if args.warmup < 1 or args.iterations < 1:
        parser.error('Warmup and iterations must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; run in a GPU-enabled shell')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original_module = load_original_module(args.reference_root)
    original_module.find_ffmpeg = lambda: args.ffmpeg
    timestamps = np.load(args.reference_root / 'five_crop_results/timestamps_ms.npy')
    historical = np.load(args.reference_root / 'five_crop_results/audio.npy')
    if timestamps.shape != (63,) or timestamps.dtype != np.float64 or historical.shape != (63,128) or historical.dtype != np.float32:
        raise ValueError('Unexpected historical audio or timestamp shape/type')
    if not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0):
        raise ValueError('Invalid timestamps')
    waveform, windows, mel = preprocess(original_module, args.video, timestamps)
    report = dict(target=TARGET, torch=torch.__version__, cuda=torch.version.cuda,
                  onnx=onnx.__version__, onnxruntime=ort.__version__, numpy=np.__version__,
                  ffmpeg=subprocess.check_output([str(args.ffmpeg), '-version'], text=True).splitlines()[0],
                  video_name=args.video.name, video_sha256=sha256(args.video), checkpoint_sha256=CHECKPOINT_SHA256,
                  historical_audio_sha256=sha256(args.reference_root / 'five_crop_results/audio.npy'),
                  timestamps_sha256=sha256(args.reference_root / 'five_crop_results/timestamps_ms.npy'),
                  waveform_samples=len(waveform), waveform_peak=float(np.abs(waveform).max()),
                  sample_rate=16000, window_samples=15600, stft_window=400, stft_hop=160,
                  fft_length=512, mel_bands=64, mel_min_hz=125, mel_max_hz=7500, log_offset=0.01,
                  first_window_left_padding=max(0, 15600-int(round(float(timestamps[0])*16))),
                  reference_device='cpu', reference_batch=1, comparisons={}, historical={}, benchmark={})
    original = original_module.make_vggish()
    model = VGGishEmbedding(original)
    count = sum(p.numel() for p in model.parameters())
    fc = sum(p.numel() for p in model.embeddings.parameters())
    report['parameters'] = dict(total=count, fully_connected=fc, fp32_bytes=count*4, fp16_bytes=count*2)
    expected = infer(original, mel, 'cpu')
    cpu = infer(model, mel, 'cpu')
    original_batch16 = infer(original, mel, 'cpu', batch=16)
    report['comparisons']['standalone_vs_original_cpu'] = compare(cpu, expected)
    report['comparisons']['original_batch16_vs_batch1'] = compare(original_batch16, expected)
    report['historical']['cpu_batch1'] = compare(cpu, historical)
    report['historical']['original_cpu_batch16'] = compare(original_batch16, historical)
    print('CPU and historical:', report['comparisons'], report['historical'], flush=True)
    if args.device == 'cuda':
        model.cuda()
        cuda = infer(model, mel, 'cuda')
        report['comparisons']['cuda_vs_cpu'] = compare(cuda, cpu)
        report['historical']['cuda_batch1'] = compare(cuda, historical)
        report['gpu'] = torch.cuda.get_device_name()
        report['benchmark'] = benchmark(model, mel[:1], args.warmup, args.iterations)
        print('CUDA:', report['comparisons']['cuda_vs_cpu'], report['benchmark'], flush=True)
        model.cpu()
        torch.cuda.empty_cache()
    else:
        cuda = None
    del original, model
    report['graph'] = inspect_graph(args.onnx)
    ort_cpu = run_ort_cpu(args.onnx, mel)
    report['comparisons']['onnx_cpu_vs_torch_cpu'] = compare(ort_cpu, cpu)
    print('ONNX CPU:', report['comparisons']['onnx_cpu_vs_torch_cpu'], flush=True)
    if cuda is not None and 'CUDAExecutionProvider' in ort.get_available_providers():
        try:
            ort_cuda, provider_options = run_ort_cuda(args.onnx, mel)
            report['comparisons']['onnx_cuda_vs_torch_cuda'] = compare(ort_cuda, cuda)
            report['comparisons']['onnx_cuda_vs_torch_cpu'] = compare(ort_cuda, cpu)
            report['onnx_cuda_provider_options'] = provider_options
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
            report['onnx_cuda_unavailable'] = str(exc)
        print('ONNX CUDA:', {k:v for k,v in report['comparisons'].items() if 'onnx_cuda' in k},
              report.get('onnx_cuda_unavailable', ''), flush=True)
    else:
        report['onnx_cuda_unavailable'] = 'CUDA execution not requested or provider unavailable'
    report['causal_scores'] = causal_check(args.reference_root, cpu)
    args.output.mkdir(parents=True, exist_ok=True)
    report['arrays'] = {name: save_array(args.output, name, values) for name, values in
                        [('waveform_windows', windows), ('log_mel', mel), ('audio_features', cpu)]}
    np.save(args.output / 'timestamps_ms.npy', timestamps)
    report['arrays']['timestamps_ms'] = dict(shape=list(timestamps.shape), dtype=timestamps.dtype.str,
                                              bytes=timestamps.nbytes)
    (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    artifacts = sorted(args.output.glob('*.npy')) + sorted(args.output.glob('*.bin')) + [args.output/'manifest.json', args.onnx]
    (args.output / 'SHA256SUMS').write_text(''.join(f'{sha256(p)}  {os.path.relpath(p.resolve(), PROJECT)}\n' for p in artifacts))
    print(json.dumps(report, indent=2), flush=True)
    return 0 if all(c['passed'] for c in report['comparisons'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
