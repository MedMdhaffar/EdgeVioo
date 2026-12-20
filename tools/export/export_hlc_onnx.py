"""Export the five-crop streaming HLC model and validate it with ONNX Runtime."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

from tools.export.hlc_online import HLCOnline, load_checkpoint
from tools.validation.validate_hlc import (
    DEFAULT_REFERENCE,
    PROJECT,
    TOLERANCE,
    compare,
    scores,
    verify_assets,
)


OPSET = 11
INPUTS = {"features": (5, 1152), "history": (5, 32, 4)}
OUTPUTS = {"logits": (5,), "updated_history": (5, 32, 4)}


def export_model(model, path):
    examples = tuple(torch.zeros(shape, dtype=torch.float32) for shape in INPUTS.values())
    # Use the legacy exporter to preserve the requested older ONNX opset.
    torch.onnx.export(
        model,
        examples,
        str(path),
        input_names=list(INPUTS),
        output_names=list(OUTPUTS),
        opset_version=OPSET,
        dynamo=False,
        external_data=False,
    )
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph, full_check=True)
    if [(item.domain, item.version) for item in graph.opset_import] != [("", OPSET)]:
        raise ValueError("Unexpected ONNX operator set")
    print(f"ONNX checker passed | opset {OPSET} | IR {graph.ir_version}")
    print("Operators:", ", ".join(sorted({node.op_type for node in graph.graph.node})))


def validate_bindings(bindings, expected):
    actual = {binding.name: (tuple(binding.shape), binding.type) for binding in bindings}
    contract = {name: (shape, "tensor(float)") for name, shape in expected.items()}
    if actual != contract:
        raise ValueError(f"Unexpected ONNX bindings: {actual}; expected {contract}")


def replay_onnx(session, features):
    history = np.zeros(INPUTS["history"], dtype=np.float32)
    logits = []
    histories = []
    for index in range(features.shape[1]):
        value, history = session.run(
            list(OUTPUTS),
            {"features": np.ascontiguousarray(features[:, index, :]), "history": history},
        )
        logits.append(torch.from_numpy(value))
        histories.append(torch.from_numpy(history))
    return torch.stack(logits, dim=1), torch.stack(histories, dim=1)


@torch.inference_mode()
def validate_export(model, path, features, saved):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    validate_bindings(session.get_inputs(), INPUTS)
    validate_bindings(session.get_outputs(), OUTPUTS)

    history = features.new_zeros(INPUTS["history"])
    torch_logits = []
    torch_histories = []
    for snippet in features.unbind(dim=1):
        logits, history = model(snippet, history)
        torch_logits.append(logits)
        torch_histories.append(history)
    expected_logits = torch.stack(torch_logits, dim=1)
    expected_history = torch.stack(torch_histories, dim=1)

    actual, actual_history = replay_onnx(session, features.numpy())
    repeated, repeated_history = replay_onnx(session, features.numpy())
    full = model.full_sequence(features)
    checks = [
        compare("ONNX vs PyTorch logits", actual, expected_logits),
        compare("ONNX vs PyTorch projected history", actual_history, expected_history),
        compare("ONNX vs PyTorch crop probabilities", actual.sigmoid(), full.sigmoid()),
        compare("ONNX vs PyTorch scene scores", scores(actual), scores(full)),
        compare("ONNX reset and replay (logits)", repeated, actual),
        compare("ONNX reset and replay (history)", repeated_history, actual_history),
    ]

    midpoint = features.shape[1] // 2
    changed = features.clone()
    changed[:, midpoint:] = 0
    changed_logits, changed_history = replay_onnx(session, changed.numpy())
    checks.extend([
        compare("ONNX causality (logits)", changed_logits[:, :midpoint], actual[:, :midpoint]),
        compare("ONNX causality (history)", changed_history[:, :midpoint], actual_history[:, :midpoint]),
    ])
    changed = features.clone()
    changed[0] = 0
    changed_logits, changed_history = replay_onnx(session, changed.numpy())
    checks.extend([
        compare("ONNX independent crops (logits)", changed_logits[1:], actual[1:]),
        compare("ONNX independent crops (history)", changed_history[1:], actual_history[1:]),
    ])
    # Preserve the historical reference discrepancy as a separate acceptance result.
    historical_pass = compare("ONNX vs historical saved scores", scores(actual), saved)
    return all(checks), historical_pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=PROJECT / "models/onnx/hlc_online.onnx")
    args = parser.parse_args()

    root = args.reference_root.resolve()
    verify_assets(root)
    model = HLCOnline.from_state_dict(load_checkpoint(root / "ckpt/wsanodet_mix2.pkl"))
    features = torch.from_numpy(np.load(root / "five_crop_results/video_model_input_5crop.npy"))
    saved = torch.from_numpy(np.load(root / "five_crop_results/online_snippet_scores.npy"))
    if features.shape != (5, 63, 1152) or saved.shape != (63,):
        raise ValueError(f"Unexpected reference shapes: {features.shape}, {saved.shape}")
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (features, saved)):
        raise ValueError("Expected finite FP32 reference arrays")

    torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Publish the model only after successful graph and runtime validation.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        candidate = Path(directory) / args.output.name
        export_model(model, candidate)
        passed, historical_pass = validate_export(model, candidate, features, saved)
        if not passed:
            print(f"FAIL Phase 1.4 ONNX parity at absolute tolerance {TOLERANCE:g}")
            return 1
        candidate.replace(args.output)

    print(f"PASS Phase 1.4 ONNX parity at absolute tolerance {TOLERANCE:g}")
    print(f"Historical reference parity: {'PASS' if historical_pass else 'FAIL'}")
    print(f"Exported {args.output} ({args.output.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
