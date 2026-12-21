#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/preflight.sh hlc
mkdir -p results/benchmarks
run=$(mktemp -d "results/benchmarks/hlc_replay_XXXXXX")
echo "Logs: $run"
status=0
for mode in fp32 fp16; do
  echo "HLC $mode"
  args=()
  if [[ $mode == fp16 ]]; then args+=(--measure-only); fi
  if ! ./build/edgevio --validate-hlc --engine "models/engines/hlc_online_$mode.engine" \
       "${args[@]}" > "$run/$mode.log" 2>&1; then
    status=1
  fi
  tail -5 "$run/$mode.log"
done
exit "$status"
