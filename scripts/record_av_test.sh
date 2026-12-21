#!/usr/bin/env bash
# Record both sources against one GStreamer clock. Preserve original timestamps.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/av_tests
case "${1:-live}" in
  live)
    video=(v4l2src device=/dev/video0 num-buffers=900)
    audio=(alsasrc device=hw:Headset,0 latency-time=10000 num-buffers=3000)
    echo "Clap visibly at about 3, 15 and 27 seconds."
    ;;
  --synthetic)
    video=(videotestsrc num-buffers=30 ! video/x-raw,width=640,height=480,framerate=30/1 ! jpegenc)
    audio=(audiotestsrc samplesperbuffer=160 num-buffers=100)
    ;;
  *) echo "Usage: $0 [--synthetic]" >&2; exit 2 ;;
esac
out=$(mktemp --suffix=.mkv "results/av_tests/${1:-live}_XXXXXX")
echo "Recording to $out"
timeout -k 5s -s INT 45s gst-launch-1.0 -e matroskamux name=mux ! filesink location="$out" \
  "${video[@]}" ! 'image/jpeg,width=640,height=480,framerate=30/1' ! queue ! mux. \
  "${audio[@]}" ! 'audio/x-raw,format=S16LE,rate=16000,channels=1' ! queue ! mux.
ffprobe -v error -count_packets -show_entries stream=codec_name,width,height,sample_rate,channels,start_time,nb_read_packets:format=duration "$out"
ffmpeg -hide_banner -i "$out" -vn -af volumedetect -f null - 2>&1 | grep -E 'mean_volume|max_volume'
echo "Saved $out"
