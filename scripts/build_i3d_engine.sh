#!/usr/bin/env bash
# Build one precision and batch size at a time on the target Jetson.
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
batch=${1:-b1}
precision=${2:-fp16}
[[ $batch =~ ^b[15]$ && $precision =~ ^fp(16|32)$ && $# -le 2 ]] ||
  { echo "Usage: $0 [b1|b5] [fp16|fp32]" >&2; exit 2; }
trt=/usr/src/tensorrt/bin/trtexec
[[ -x build/edgevio && -x $trt ]] || { echo "Build EdgeVio and check trtexec" >&2; exit 1; }
sha256sum --quiet -c data/reference/i3d/SHA256SUMS
name=i3d_rgb_${batch}_${precision}
onnx=models/onnx/i3d_rgb_$batch.onnx
mkdir -p models/engines results/benchmarks
run=$(mktemp -d "results/benchmarks/${name}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "Logs: $run"
flags=(--noTF32)
check=()
if [[ $precision == fp16 ]]; then
  flags+=(--fp16)
  check+=(--measure-only)
fi
{
  date -Is
  sha256sum "$onnx"
  dpkg-query -W libnvinfer8 libnvonnxparsers8
  free -m
} > "$run/environment.txt"
plan=$run/$name.engine
echo "Building $name with ${WORKSPACE_MB:-64} MiB workspace"
start=$SECONDS
if ! "$trt" --onnx="$onnx" --workspace="${WORKSPACE_MB:-64}" "${flags[@]}" \
    --buildOnly --saveEngine="$plan" > "$run/build.log" 2>&1 || [[ ! -s $plan ]]; then
  tail -30 "$run/build.log" >&2
  exit 1
fi
echo "Build seconds: $((SECONDS-start))" | tee "$run/summary.txt"
if ! "$trt" --loadEngine="$plan" --warmUp=500 --duration=0 --iterations=20 \
    --exportTimes="$run/times.json" > "$run/bench.log" 2>&1 || [[ ! -s $run/times.json ]]; then
  tail -30 "$run/bench.log" >&2
  exit 1
fi
grep -E '\[I\] (Throughput:|GPU Compute Time:|Latency:|End-to-End Host Latency:)' "$run/bench.log" | tee -a "$run/summary.txt"
# A strict mismatch leaves the candidate in the run directory for investigation.
./build/edgevio "--validate-i3d-$batch" --engine "$plan" "${check[@]}" 2>&1 | tee "$run/replay.log"
mv "$plan" "models/engines/$name.engine"
sha256sum "models/engines/$name.engine" | tee -a "$run/summary.txt"
