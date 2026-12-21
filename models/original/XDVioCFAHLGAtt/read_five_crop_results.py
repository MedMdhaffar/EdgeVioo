#!/usr/bin/env python3
"""Inspect and summarize outputs produced by run_five_crop_inference.py."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DEFAULT_RESULTS = Path(__file__).resolve().parent / "five_crop_results_cfa_hlgatt"
RESULT_SCHEMA = "cfa_hlgatt.single_output.v1"
PREDICTION_FILES = {
    "snippet_scores": "anomaly_snippet_scores.npy",
    "frame_scores": "anomaly_frame_scores.npy",
    "csv": "scores.csv",
}
CSV_FIELDS = ("snippet", "start_seconds", "end_seconds", "anomaly_score")
LEGACY_FILES = ("offline_snippet_scores.npy", "online_snippet_scores.npy",
                "offline_frame_scores.npy", "online_frame_scores.npy")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results_dir",
        type=Path,
        nargs="?",
        default=DEFAULT_RESULTS,
        help=f"results directory (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="anomaly threshold between 0 and 1 (default: 0.5)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="number of strongest snippets to print (default: 10)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="save the anomaly-score curve as scores.png (requires matplotlib)",
    )
    return parser.parse_args(argv)


def load_array(directory: Path, name: str) -> np.ndarray:
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing result file: {path}")
    values = np.load(path, allow_pickle=False)
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError(f"{path} must contain finite numeric values (no NaN or infinity)")
    return values


def load_csv(directory: Path) -> list[dict[str, str]]:
    path = directory / PREDICTION_FILES["csv"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing result file: {path}")
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError(f"{path}: expected single-stream columns {CSV_FIELDS}; "
                             "legacy offline/online CSV files are not supported")
        return list(reader)


def merged_intervals(
    rows: list[dict[str, str]], score_name: str, threshold: float
) -> list[tuple[float, float, float, int]]:
    """Merge adjacent snippets above threshold into continuous intervals."""
    intervals: list[tuple[float, float, float, int]] = []
    start = end = peak = None
    count = 0

    for row in rows:
        row_start = float(row["start_seconds"])
        row_end = float(row["end_seconds"])
        score = float(row[score_name])
        if score >= threshold:
            if start is None:
                start, end, peak, count = row_start, row_end, score, 1
            elif np.isclose(row_start, end):
                end = row_end
                peak = max(float(peak), score)
                count += 1
            else:
                intervals.append((float(start), float(end), float(peak), count))
                start, end, peak, count = row_start, row_end, score, 1
        elif start is not None:
            intervals.append((float(start), float(end), float(peak), count))
            start = end = peak = None
            count = 0

    if start is not None:
        intervals.append((float(start), float(end), float(peak), count))
    return intervals


def save_plot(
    directory: Path,
    rows: list[dict[str, str]],
    threshold: float,
) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Install matplotlib to use --plot") from error

    times = [float(row["end_seconds"]) for row in rows]
    scores = [float(row["anomaly_score"]) for row in rows]

    figure, axis = plt.subplots(figsize=(11, 4))
    axis.plot(times, scores, label="Anomaly score", linewidth=1.8,
              marker="o" if len(rows) == 1 else None)
    axis.axhline(threshold, color="red", linestyle="--", label=f"Threshold {threshold:g}")
    axis.set(xlabel="Snippet end time (seconds)", ylabel="Anomaly score", ylim=(0, 1))
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    destination = directory / "scores.png"
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def load_results(directory: Path):
    """Validate a completed single-stream result set; legacy/mixed schemas fail."""
    legacy = [name for name in LEGACY_FILES if (directory / name).exists()]
    if legacy:
        raise ValueError(f"Legacy two-stream artifacts in {directory}: {', '.join(legacy)}. "
                         "Keep this folder intact and generate new-model results in a new directory.")
    with (directory / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    if not isinstance(manifest, dict) or manifest.get("schema") != RESULT_SCHEMA:
        raise ValueError(f"Unsupported/legacy result schema; expected {RESULT_SCHEMA}. "
                         "Regenerate results with the single-output CFA/HLGAtt runner.")
    required = ("source", "checkpoint", "model_settings", "retained_snippets",
                "retained_frames", "scored_duration_seconds", "score_coverage",
                "score_semantics", "geometry_precision")
    missing = [name for name in required if name not in manifest]
    if missing:
        raise ValueError(f"Manifest is missing required metadata: {', '.join(missing)}")
    temporal_length = manifest["retained_snippets"]
    if type(temporal_length) is not int or temporal_length < 1:
        raise ValueError("Manifest retained_snippets must be a positive integer")
    metadata = {
        "architecture": "cfa_hlgatt", "fps": 24, "frames_per_snippet": 16,
        "retained_frames": temporal_length * 16,
        "crop_order": ["center", "top_left", "top_right", "bottom_left", "bottom_right"],
        "crop_aggregation": "mean_crop_sigmoid_logits",
        "prediction_files": PREDICTION_FILES,
        "model_input_shape": [5, temporal_length, 1152],
        "rgb_feature_dim": 1024, "audio_feature_dim": 128,
        "resize_short_side": 256, "crop_size": 224, "geometry_precision": "float64",
        "tail_policy": "discard final frame, then discard incomplete snippet",
    }
    for name, expected in metadata.items():
        if manifest.get(name) != expected:
            raise ValueError(f"Manifest {name}: expected {expected!r}, got {manifest.get(name)!r}")
    for name in ("source", "checkpoint", "score_coverage", "score_semantics"):
        if not isinstance(manifest[name], str) or not manifest[name]:
            raise ValueError(f"Manifest {name} must be a nonempty string")
    settings = manifest["model_settings"]
    if (not isinstance(settings, dict) or settings.get("feature_size") != 1152
            or settings.get("num_classes") != 1):
        raise ValueError("Manifest model_settings must describe the 1152-feature binary detector")
    duration = manifest["scored_duration_seconds"]
    if (not isinstance(duration, (int, float))
            or not np.isclose(duration, temporal_length * 16 / 24, rtol=0, atol=1e-9)):
        raise ValueError("Manifest scored duration does not match the retained snippet count")

    expected_shapes = {
        **{f"rgb_{index}.npy": (temporal_length, 1024) for index in range(5)},
        "audio.npy": (temporal_length, 128),
        "timestamps_ms.npy": (temporal_length,),
        "video_model_input_5crop.npy": (5, temporal_length, 1152),
        PREDICTION_FILES["snippet_scores"]: (temporal_length,),
        PREDICTION_FILES["frame_scores"]: (temporal_length * 16,),
    }
    arrays = {name: load_array(directory, name) for name in expected_shapes}
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {arrays[name].shape}")
    model_input = arrays["video_model_input_5crop.npy"]
    if model_input.dtype != np.float32:
        raise ValueError("Saved model input must be float32")
    for index in range(5):
        if not np.array_equal(model_input[index, :, :1024], arrays[f"rgb_{index}.npy"]):
            raise ValueError(f"Saved model input RGB crop {index} disagrees with its feature file")
    if not np.array_equal(model_input[:, :, 1024:], np.broadcast_to(
            arrays["audio.npy"], (5, temporal_length, 128))):
        raise ValueError("Saved model input audio disagrees with the shared audio feature file")
    snippet_scores = arrays[PREDICTION_FILES["snippet_scores"]]
    if np.any((snippet_scores < 0) | (snippet_scores > 1)):
        raise ValueError("Anomaly scores must be in [0,1]")
    if not np.array_equal(arrays[PREDICTION_FILES["frame_scores"]], np.repeat(snippet_scores, 16)):
        raise ValueError("Frame scores must repeat each snippet score exactly 16 times")

    rows = load_csv(directory)
    if len(rows) != temporal_length:
        raise ValueError(f"scores.csv: expected {temporal_length} rows, got {len(rows)}")
    try:
        if any(set(row) != set(CSV_FIELDS) or any(v is None for v in row.values()) for row in rows):
            raise ValueError("missing or extra CSV fields")
        indices = np.array([int(row["snippet"]) for row in rows])
        starts = np.array([float(row["start_seconds"]) for row in rows])
        ends = np.array([float(row["end_seconds"]) for row in rows])
        csv_scores = np.array([float(row["anomaly_score"]) for row in rows])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Malformed scores.csv values: {error}") from error
    if not np.array_equal(indices, np.arange(temporal_length)):
        raise ValueError("CSV snippet indices must retain consecutive temporal ordering")
    if (not np.allclose(starts, np.arange(temporal_length) * 16 / 24, rtol=0, atol=1e-9)
            or not np.allclose(ends, (np.arange(temporal_length) + 1) * 16 / 24, rtol=0, atol=1e-9)):
        raise ValueError("CSV times must match consecutive 16-frame snippets at 24 FPS")
    if not np.allclose(arrays["timestamps_ms.npy"], ends * 1000, rtol=0, atol=1e-6):
        raise ValueError("Feature timestamps do not match the CSV snippet end times")
    if not np.allclose(csv_scores, snippet_scores, rtol=1e-7, atol=1e-8):
        raise ValueError("CSV anomaly scores disagree with the snippet-score array")
    return arrays, rows, manifest


def main(args=None) -> None:
    args = parse_args() if args is None else args
    directory = args.results_dir.resolve()
    if not 0 <= args.threshold <= 1:
        raise ValueError("--threshold must be between 0 and 1")
    if args.top < 0:
        raise ValueError("--top cannot be negative")
    arrays, rows, manifest = load_results(directory)
    temporal_length = manifest["retained_snippets"]

    print(f"Results directory: {directory}")
    print(f"Source video:      {manifest['source']}")
    print(f"Architecture:      {manifest['architecture']}")
    print(f"Checkpoint:        {manifest['checkpoint']}")
    print(f"Snippets:          {temporal_length}")
    print(f"Duration scored:   {manifest['scored_duration_seconds']:.3f} seconds (retained snippets only)")
    print(f"Tail policy:       {manifest['tail_policy']}")
    print("Scores are uncalibrated sigmoid-derived anomaly scores.")
    print("\nFiles:")
    for name, values in arrays.items():
        print(f"  {name:<32} shape={str(values.shape):<16} dtype={values.dtype}")

    ranked = sorted(rows, key=lambda row: float(row["anomaly_score"]), reverse=True)
    print(f"\nTop {min(args.top, len(ranked))} anomaly-score snippets:")
    print("  snippet   start      end       score")
    for row in ranked[: args.top]:
        print(
            f"  {int(row['snippet']):>7}  "
            f"{float(row['start_seconds']):>7.3f}  "
            f"{float(row['end_seconds']):>7.3f}  "
            f"{float(row['anomaly_score']):>10.6f}"
        )

    intervals = merged_intervals(rows, "anomaly_score", args.threshold)
    print(f"\nMerged anomaly intervals at threshold >= {args.threshold:g}:")
    if not intervals:
        print("  None")
    else:
        print("  start      end       peak       snippets")
        for start, end, peak, count in intervals:
            print(f"  {start:>7.3f}  {end:>7.3f}  {peak:>10.6f}  {count:>8}")

    if args.plot:
        print(f"\nPlot saved to: {save_plot(directory, rows, args.threshold)}")


if __name__ == "__main__":
    main()
