"""Compare streaming HLC inference with original and saved MIX2 predictions."""

import argparse
import csv
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from tools.export.hlc_online import HLCOnline, load_checkpoint


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = PROJECT / "models/original/EdgeVioo/XDVioOriginalModel"
TOLERANCE = 1e-5


def verify_assets(root):
    manifest = PROJECT / "configs/reference.sha256"
    prefix = DEFAULT_REFERENCE.relative_to(PROJECT).as_posix() + "/"
    required = (
        "ckpt/wsanodet_mix2.pkl",
        "five_crop_results/video_model_input_5crop.npy",
        "five_crop_results/online_snippet_scores.npy",
    )
    hashes = {path.removeprefix(prefix): digest
              for digest, path in (line.split() for line in manifest.read_text().splitlines())}
    for name in required:
        path = root / name
        with path.open("rb") as asset:
            digest = hashlib.file_digest(asset, "sha256").hexdigest()
        if digest != hashes[name]:
            raise ValueError(f"Reference checksum mismatch: {path}")


def stream(model, features):
    history = features.new_zeros((features.shape[0], 32, 4))
    logits = []
    for snippet in features.unbind(dim=1):
        value, history = model(snippet, history)
        logits.append(value)
    return torch.stack(logits, dim=1)


def scores(logits):
    return logits.sigmoid().mean(dim=0)


def compare(label, actual, expected):
    error = (actual - expected).abs()
    maximum = error.max().item()
    worst = np.unravel_index(error.argmax().item(), tuple(error.shape))
    passed = bool(torch.isfinite(error).all()) and maximum <= TOLERANCE
    matched = (error <= TOLERANCE).sum().item()
    print(f"  {'PASS' if passed else 'FAIL'} {label}: max={maximum:.9g}, "
          f"mean={error.mean().item():.9g}, worst index={worst}, "
          f"within tolerance={matched}/{error.numel()}")
    return passed


@torch.inference_mode()
def validate(device, state, inputs, reference, original_class):
    model = HLCOnline.from_state_dict(state).to(device)
    original = original_class(SimpleNamespace(
        feature_size=1152, num_classes=1, max_seqlen=inputs.shape[1]
    ))
    original.load_state_dict(state)
    original.to(device).eval()
    features = inputs.to(device)
    expected = reference.to(device)

    _, original_logits = original(features, seq_len=None)
    original_logits = original_logits.squeeze(-1)
    full = model.full_sequence(features)
    incremental = stream(model, features)
    predicted = scores(incremental)

    print(f"\n{device.upper()} | {features.shape[1]} snippets | "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")
    checks = [
        compare("original vs saved", scores(original_logits), expected),
        compare("standalone vs original (crop probabilities)", full.sigmoid(), original_logits.sigmoid()),
        compare("stream vs full (crop probabilities)", incremental.sigmoid(), full.sigmoid()),
        compare("stream vs saved", predicted, expected),
        compare("reset and replay", stream(model, features).sigmoid(), incremental.sigmoid()),
    ]
    # Change future snippets; all earlier probabilities must remain identical.
    midpoint = features.shape[1] // 2
    changed = features.clone()
    changed[:, midpoint:] = 0
    checks.append(compare("causality", stream(model, changed)[:, :midpoint].sigmoid(),
                          incremental[:, :midpoint].sigmoid()))
    # Each crop must produce the same result when replayed independently.
    independent = torch.cat([stream(model, crop.unsqueeze(0)) for crop in features], dim=0)
    checks.append(compare("independent crop histories", independent.sigmoid(), incremental.sigmoid()))

    # Neither diagnostic changes the FP32 acceptance result.
    if device == "cpu":
        double_model = HLCOnline.from_state_dict(state).to(dtype=torch.float64)
        precise = scores(double_model.full_sequence(inputs.double()))
        compare("FP64 diagnostic vs saved", precise, reference.double())
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            _, tf32_logits = original(features, seq_len=None)
            compare("TF32 diagnostic vs saved", scores(tf32_logits.squeeze(-1)), expected)
        finally:
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
    return all(checks), predicted.cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument("--output", type=Path, help="Optional per-snippet CSV output")
    args = parser.parse_args()
    root = args.reference_root.resolve()
    verify_assets(root)
    state = load_checkpoint(root / "ckpt/wsanodet_mix2.pkl")
    inputs = torch.from_numpy(np.load(root / "five_crop_results/video_model_input_5crop.npy"))
    saved = torch.from_numpy(np.load(root / "five_crop_results/online_snippet_scores.npy"))
    if inputs.shape != (5, 63, 1152) or saved.shape != (63,):
        raise ValueError(f"Unexpected reference shapes: {inputs.shape}, {saved.shape}")
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (inputs, saved)):
        raise ValueError("Expected finite FP32 reference arrays")

    sys.path.insert(0, str(root))
    from model import Model

    # Require FP32 arithmetic for the acceptance checks.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    devices = ("cpu", "cuda") if args.device == "both" else (args.device,)
    if "cuda" in devices and not torch.cuda.is_available():
        parser.error("CUDA unavailable; select --device cpu or run in a GPU-enabled shell.")
    results = {}
    passed = True
    for device in devices:
        ok, results[device] = validate(device, state, inputs, saved, Model)
        passed &= ok
    if len(results) == 2:
        passed &= compare("CPU vs CUDA streaming", results["cpu"], results["cuda"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["snippet", "reference", *results])
            for index, value in enumerate(saved):
                writer.writerow([index, value.item(), *(pred[index].item() for pred in results.values())])
    print(f"\n{'PASS' if passed else 'FAIL'} Phase 1.3 at absolute tolerance {TOLERANCE:g}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
