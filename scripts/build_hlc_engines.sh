#!/usr/bin/env bash
# Build on the target GPU. Publish each plan only after a separate reload test.
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
trt=/usr/src/tensorrt/bin/trtexec
model=models/onnx/hlc_online.onnx
expected=debc0be48aa579f29e8a2e2465bce31418dceba08a51cc6ba3fd3313893155de
case "${1:-both}" in
  both) modes=(fp32 fp16) ;;
  fp32|fp16) modes=("$1") ;;
  *) echo "Usage: $0 [both|fp32|fp16]" >&2; exit 2 ;;
esac
[[ -x "$trt" ]] || { echo "Missing $trt" >&2; exit 1; }
printf '%s  %s\n' "$expected" "$model" | sha256sum -c -
mkdir -p models/engines results/benchmarks
run=$(mktemp -d "results/benchmarks/hlc_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "Logs: $run"
stage=$(mktemp -d models/engines/.hlc.XXXXXX)
trap 'rm -f "$stage/plan.engine"; rmdir "$stage"' EXIT
{
  date -Is
  sha256sum "$model"
  dpkg-query -W libnvinfer8 libnvonnxparsers8
  free -m
} > "$run/environment.txt"
for mode in "${modes[@]}"; do
  flags=(--noTF32)
  if [[ $mode == fp16 ]]; then flags+=(--fp16); fi
  log="$run/$mode"
  dest="models/engines/hlc_online_$mode.engine"
  echo "Building $mode"
  start=$SECONDS
  if ! "$trt" --onnx="$model" --workspace=64 "${flags[@]}" --buildOnly \
       --saveEngine="$stage/plan.engine" > "$log.build.log" 2>&1 || [[ ! -s "$stage/plan.engine" ]]; then
    tail -30 "$log.build.log" >&2
    echo "Build failed. See $log.build.log" >&2
    exit 1
  fi
  echo "Build wall time (whole seconds): $((SECONDS-start))" | tee "$log.summary"
  if ! "$trt" --loadEngine="$stage/plan.engine" --warmUp=500 --duration=0 \
       --iterations=1000 --exportTimes="$log.times.json" > "$log.bench.log" 2>&1 ||
       [[ ! -s "$log.times.json" ]]; then
    tail -30 "$log.bench.log" >&2
    echo "Reload or benchmark failed. See $log.bench.log" >&2
    exit 1
  fi
  mv -f "$stage/plan.engine" "$dest"
  {
    stat -c '%n %s bytes' "$dest"
    sha256sum "$dest"
    grep -Ei 'throughput:|latency:|GPU compute time:|GPU latency:|PASSED' "$log.bench.log" || true
  } | tee -a "$log.summary"
done
echo "Completed. Timing uses synthetic inputs. Stateful parity requires Phase 1.6."
