#!/usr/bin/env bash
# Validate the five-crop CUDA path against paired RGB and PyTorch fixtures.
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --quiet -c data/reference/i3d/SHA256SUMS
./build/edgevio --check-preprocess
mkdir -p results/benchmarks
run=$(mktemp -d results/benchmarks/cuda_preprocess_XXXXXX)
echo "Logs: $run"
for precision in fp32 fp16; do
  flags=()
  if [[ $precision == fp16 ]]; then flags+=(--measure-only); fi
  echo "Testing all five crops with $precision"
  ./build/edgevio --validate-cuda-i3d-b1 --engine "models/engines/i3d_rgb_b1_$precision.engine" \
      "${flags[@]}" 2>&1 | tee "$run/$precision.log"
done
