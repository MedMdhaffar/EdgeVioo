#!/usr/bin/env bash
# Read-only inventory. Keep later hardware dependencies separate from HLC readiness.
set -eu
cd "$(dirname "$0")/.."
root=models/original/EdgeVioo/XDVioOriginalModel
models=$root/video_features/models
status=0
case "${1:-hlc}" in
  hlc) grep -E '/(wsanodet_mix2.pkl|video_model_input_5crop.npy|online_snippet_scores.npy)$' configs/reference.sha256 | sha256sum -c - || status=1 ;;
  full) sha256sum -c configs/reference.sha256 || status=1 ;;
  *) echo "Usage: $0 [hlc|full]" >&2; exit 2 ;;
esac
for file in "$root"/{model.py,features.py,run_five_crop_inference.py}  "$models/i3d/i3d_src/i3d_net.py" "$models/vggish/vggish_src/mel_features.py"  "$models/vggish/hub/checkpoints/vggish-10086976.pth"; do
    if [[ ! -s "$file" ]]; then
        echo "Missing or empty: $file"
        if [[ ${1:-hlc} == full || $file == "$root/model.py" ]]; then status=1; fi
    fi
done
for tool in cmake g++ deepstream-app gst-launch-1.0 arecord; do
    command -v "$tool" || echo "Not on PATH: $tool"
done
compgen -G '/dev/video*' || echo "No visible video device nodes"
echo "Device and tool listings are informational. No capture or inference attempted."
exit "$status"
