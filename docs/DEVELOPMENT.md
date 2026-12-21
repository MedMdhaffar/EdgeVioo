# EdgeVio development guide

## 1. Goal and scope

Build a headless C++ application that receives Havit USB video and USB microphone audio, estimates a scene-level violence score every 16 frames and reports timestamped results over SSH. Use DeepStream and GStreamer for live media and TensorRT for inference. Python is permitted for reference evaluation, model preparation, export and validation. The deployed executable should run independently of Python.

The trained detector follows Wu et al., [Not only Look, but also Listen](https://arxiv.org/abs/2007.04687). The [upstream XDVioDet repository](https://github.com/Roc-Ng/XDVioDet) explains the research model. Our own checkpoint and local five-crop code define deployment behavior. The output is a score for a time interval. It does not identify people, locate an individual or establish that violence occurred. Keep human review in the loop.

**First milestone** — reproduce all 63 saved causal scores one snippet at a time. No camera, microphone, MP4 or feature extractor is needed for this test.

**Demo target** — show continuous scores with media timestamps, processing latency and stream status. Demonstrate prerecorded replay and live acquisition. Report which parts run together on the board and any reduced workload honestly. Reserve the last day for repeatability and the defense.

## 2. Environment and layout

The target is a Jetson Nano 2 GB Developer Kit with passive cooling, L4T 32.6.1, DeepStream 6.0, TensorRT 8.0.1, GCC 7.5 and CMake 3.10.2. Development is over SSH. The CSI sensor was identified as IMX477. Capture is unverified. The proposed MSI USB-C headset needs a data-capable adapter and a working ALSA capture device.

| Path | Responsibility |
|---|---|
| src/main.cpp | Entry point. Currently supports help and version only |
| include/edgevio | Public C++ interfaces |
| src/video, src/audio | Sampling, crops, PCM and log-mel processing |
| src/inference | TensorRT engine loading, binding checks, device buffers and execution |
| src/fusion | Timestamp pairing, feature concatenation, HLC state and crop reduction |
| src/pipeline | DeepStream sources, queues, metadata and shutdown |
| src/monitoring | Timing, health and score reporting |
| configs | Reference checksums and future runtime profiles |
| scripts | Build, test and inventory commands |
| tools/export, tools/validation | Offline conversion and numerical comparisons |
| models/original | External training repositories, excluded from project Git |
| models/onnx, models/engines | Local exported graphs and target-built engines |
| data/videos, data/reference | Private test clips and additional validation arrays |
| tests/unit, tests/integration | Component tests and end-to-end replay tests |
| benchmarks, results | Versioned benchmark procedures and ignored local outputs |
| build | Generated CMake build and executable |

Keep original repositories unchanged. Do not use the training script's default output directory when regenerating predictions. Use a separate run directory under results. Never commit private media, credentials or trained binaries. The project repository has no configured remote.

## 3. Reproduce the preparation checks

From the project root, run the following. The scripts work with the installed CMake version.

```bash
./scripts/build.sh
./build/edgevio --version
./scripts/preflight.sh hlc
./scripts/preflight.sh full
```

The build configures Release, compiles with one job and runs the CLI tests. Repeat tests with `(cd build && ctest --output-on-failure)`. The scaffold has no CUDA or DeepStream link requirements yet. A passing build says nothing about inference compatibility.

The preflight compares SHA-256 digests against the files present when the scaffold was created. These detect changes, not model accuracy or provenance. The HLC mode also lists missing later dependencies without failing on them. Full mode requires all listed assets. It does not launch hardware or validate a headset, a video file or engine execution.

### Local assets

Set the reference root in the current shell.

```bash
REF="$PWD/models/original/XDVioOriginalModel"
ls "$REF/five_crop_results"
git -C "$REF" rev-parse HEAD
git -C "$REF/video_features" rev-parse HEAD
```

The inspected EdgeVioo revision begins with `5a58e63`. The nested video_features revision is `5733fe7324faa772310f68b0c13d14dee482c72f`. Restore both separately on a fresh machine. The parent contains a Git reference for video_features and lacks a submodule URL. Keep a copy of the exact trained checkpoint and reference arrays from the training machine.

| Relative to REF | Use |
|---|---|
| ckpt/wsanodet_mix2.pkl | Trained detector, including the offline and causal branches |
| model.py | Shared projection, HLC and graph branches |
| run_five_crop_inference.py | Ground truth for preprocessing and score reduction |
| features.py | End-aligned log-mel extraction and VGGish network |
| video_features/models/i3d/checkpoints/i3d_rgb.pt | RGB backbone. Optical flow is unused |
| video_features/models/vggish/hub/checkpoints/vggish-10086976.pth | Missing at setup. Restore matching weights before audio tests |
| five_crop_results/manifest.json | Reference run metadata. Its absolute paths refer to the training machine |
| five_crop_results/video_model_input_5crop.npy | Fused float32 tensor, shape [5,63,1152] |
| five_crop_results/online_snippet_scores.npy | Expected causal scores, shape [63] |
| five_crop_results/rgb_0.npy through rgb_4.npy, audio.npy | Visual and audio checkpoints for validation |
| five_crop_results/timestamps_ms.npy, scores.csv | End timestamps and both score series |

Obtain the original City of God excerpt named in the manifest for exact MP4 comparisons. The Zone.Identifier entries do not contain video. If the original is unavailable, generate a new paired reference on the training machine from the exact same authorized clip used for replay. Preserve the existing 63-snippet test.

## 4. Processing contract

```text
USB video or MP4 -> 24 FPS -> 16 frames -> five RGB crops -> I3D [5,1024]
                                                              |
USB or MP4 -> mono 16 kHz -> end-aligned log-mel -> VGGish [128]
                                                              |
                    join by snippet end time -> MIX2 [5,1152]
                                                              |
              per-crop causal HLC -> sigmoid -> mean -> score
```

Use a common media clock. Index snippets from zero. Snippet k ends at (k+1) × 16/24 seconds. Derive timestamps from the index or rational time base to avoid drift from repeated rounding. Track media time separately from wall-clock processing duration.

### Video

1. Match 24 FPS using timestamps. Convert to RGB and resize the short side to 256 with aspect ratio preserved, rounded dimensions and linear interpolation.
2. Crop 224 × 224 at center, top left, top right, bottom left and bottom right, in that order. Center offsets use floor division.
3. Pack float32 [5,3,16,224,224] in crop, channel, time, height, width order. Normalize bytes with 2x/255 − 1.
4. Run RGB-I3D in evaluation mode with feature output enabled. Expect [5,1024]. Compare each crop independently before fusion.
5. For exact file replay, match the reference one-frame lookahead and floor((N−1)/16) complete snippets. For live capture, emit after 16 frames and document the end-of-stream difference. Never include the lookahead frame in the current clip.

### Audio

1. Decode or capture mono 16 kHz audio using the same amplitude scaling as features.py. End each window at the matching snippet timestamp rounded to a sample index.
2. Gather 400 + 95 × 160 = 15,600 waveform samples (975 ms). Zero-pad unavailable history at startup. The 96 log-mel frames use a 25 ms window and 10 ms hop.
3. Match the reference mel frontend with 64 bands, 125–7500 Hz and log offset 0.01. Verify [96,64] before running VGGish. Preserve the reference transpose before flattening.
4. Use the raw 128-dimensional embeddings from features.py. Do not add PCA or quantization. Compute once per timestamp and share across all five crops.
5. If audio disappears, report degraded status and suspend validated MIX2 scores. Do not silently substitute missing audio or pair stale audio with a new clip.

### Online detector

Append audio after RGB. Apply shared pointwise convolutions 1152 → 512 → 128 and approximator layers 128 → 64 → 32 with ReLU and dropout disabled. Use the checkpoint keys conv1d1, conv1d2, approximator.0, approximator.2 and conv1d_approximator. Strip a leading module. prefix if present. Verify tensor shapes and all ten weight and bias entries.

Keep four preceding projected vectors per crop. Initialize them to zero **after projection**. Append the current vector and evaluate the width-five causal convolution oldest to newest. Apply sigmoid once to each logit and average the five probabilities. Keep independent histories across crops and streams. Reset on source changes or discontinuities. Flag the first four scores as warmup while still recording them for parity.

A simple first export can take fused input [5,1152] and history [5,32,4], then return five logits and updated history. Test this proposed interface before locking the binding names. The offline graph branches are useful for comparison only. The five-snippet context covers 3.33 seconds. A prediction can be emitted from the first snippet.

## 5. Seven-day execution checklist

### Day 1 — Establish causal parity and check sensors

- [ ] Run the HLC preflight. Record checkpoint identity and the compiler, PyTorch and export versions.
- [ ] Use Python on the preparation machine to isolate the online branch. Compare full-sequence evaluation with incremental evaluation using input[:, k, :]. Check all 63 values including startup and a second replay after reset.
- [ ] Export fixed-shape ONNX and compare outputs before transfer. Pick an opset supported by the installed TensorRT parser and record it. Build the FP32 engine on the Nano. Add C++ replay and numerical comparison.
- [ ] Propose maximum absolute score error ≤ 1e-5 for FP32. Record maximum, mean and worst index. Investigate mismatches before changing tolerance.
- [ ] Check sensor enumeration early over SSH. Test a bounded camera capture to a headless sink once visible. Connect the USB headset and identify its capture device.

```bash
ls -l /dev/video*
cat /sys/class/video4linux/*/name
systemctl is-active nvargus-daemon
gst-inspect-1.0 nvarguscamerasrc
gst-inspect-1.0 nvinfer
arecord -l
```

If device nodes are missing, compare host and SSH sandbox visibility, driver registration and Argus status. Confirm supported sensor modes before choosing capture caps. Keep file replay moving if hardware is unavailable.

### Day 2 — Decide the visual workload

- [ ] Export RGB-I3D feature output. Test one clip first and compare [1024] against the corresponding saved crop from identical frames.
- [ ] Measure single-crop, sequential five-crop and batch-five processing if memory permits. Record peak memory, warm latency and failure details. Avoid concurrent engine builds on the 2 GB board.
- [ ] If five crops exceed the 667 ms interval, test center-only as a labeled alternative. Compare with the original on the same clips. Reserve time for audio and display.

### Day 3 — Validate audio

- [ ] Recover vggish-10086976.pth from the training environment and verify its identity. Run full preflight. Export the exact embedding network.
- [ ] Compare PCM windows, mel patches and [63,128] embeddings against reference data. Test initial padding and repeated overlapping windows.
- [ ] Verify ALSA capture and resampling. Check synchronization using a visible and audible event. If delayed, continue with recorded audio paired to its source video.

### Day 4 — Integrate MP4 replay

- [ ] Connect decoding, feature extractors, timestamp pairing, state and score reduction in C++. Save raw scores before smoothing.
- [ ] Match snippet count, timestamps, crop order and per-stage shapes. Compare online scores with the Python run and explain divergence. Offline scores are a different output.
- [ ] Test short clips, missing audio, incomplete tail, repeated playback and clean shutdown. Keep one known-good demo clip locally.

### Day 5 — Switch to live sources

- [ ] Start with one Havit USB source through v4l2src and MJPEG decoding, DeepStream streammux and conversion. Keep the application headless. Adapt the installed deepstream-3d-action-recognition sample where useful.
- [ ] Feed ALSA and video buffers with a common running-time origin. Use bounded queues and asynchronous workers. Never block the capture callback on a long engine invocation.
- [ ] Report snippet index, media end time, score, warmup status, dropped snippets and queue age. On a gap reset affected history and report it. Discard stale work in whole snippets.
- [ ] Confirm Ctrl+C releases the camera and microphone and that restarting works.

### Day 6 — Measure and tune

- [ ] Compare FP32 and FP16 where feasible. Record score drift, memory, processing time and sustained temperature. Recheck after warmup with passive cooling.
- [ ] Run a sustained test. Target 1.5 scores/s with no increasing backlog. Report display FPS separately. If reducing cadence, document changed context and repeat evaluation.
- [ ] Review positive and negative clips, sports and fast movement. Calibrate any alert threshold on separate labeled validation data. The first two saved scores exceed 0.5, which alone cannot establish a suitable threshold.
- [ ] Keep the best reproducible configuration. Add an overlay or remote stream only after stable scoring.

### Day 7 — Freeze and demonstrate

- [ ] Repeat build, inventory and replay from a fresh terminal. Document exact working commands, engine versions, input devices and selected profile.
- [ ] Rehearse live capture, event scoring and shutdown. Keep MP4 replay available if sensors fail. Label separate demonstrations clearly.
- [ ] Prepare a diagram, score timeline, resource table, accuracy limitations and a short explanation of causal inference for the defense.

## 6. Experiment records and decision rules

Use one results directory per run. Include the project revision, source revisions, input identity, checkpoint hashes, precision, tensor shapes, crop count, timing method, warmup, duration and board conditions. Keep raw media local and minimize retention. Store concise anonymized benchmark summaries in benchmarks if appropriate.

Suggested per-snippet CSV header:

```csv
snippet,end_ms,score,warmup,video_ms,audio_ms,hlc_ms,queue_ms,score_age_ms,dropped,status
```

Measure GPU completion before recording latency. Report median and 95th percentile timing, peak RAM, swap activity, temperature, dropped work and scores per second. Score age measures arrival after the snippet end. Event detection delay requires a labeled onset. Report AP, precision, recall or false alarms per hour only with appropriate labels and duration. A visual plot or one parity clip cannot establish general accuracy.

Prioritize five-crop MIX2. Try sequential execution for memory pressure, then center-only for throughput. If real-time fusion remains infeasible, demonstrate validated file replay and live sensor capture separately. Preserve the evidence for each limitation. Do not describe separate components as a working live detector.

## Jetson replay

The executable uses C++17 with CUDA runtime calls and TensorRT 8.0 enqueueV2.
Build on the target with ./scripts/build.sh. CUDA 10.2 headers and libcudart are
located under /usr/local/cuda. Custom CUDA image kernels belong to Phase 2.3.

1. Run ./build/edgevio --check-fixtures to validate the fixed little-endian
   NumPy v1 feature layout, shared audio, CSV order and center crop correspondence.
2. Run ./scripts/replay_hlc.sh to exercise both HLC engines. Each pass starts
   with zero history. Pass two replays all 63 snippets. Pass three zeros the
   center crop and checks the other four logits. The CPU PyTorch score in
   results/hlc_validation.csv is the numerical target. Both the CUDA PyTorch
   scores and historical scores are reported. GPU events exclude host transfers.
3. Run ./scripts/build_i3d_engine.sh b1 fp16 and then b1 fp32 separately.
   The script verifies the I3D SHA256SUMS, builds the engine with 64 MiB of
   tactic workspace by default, measures synthetic performance and loads
   the candidate in C++ to compare all five real embeddings. The workspace
   limit does not cap total process memory. Monitor tegrastats over SSH.
4. Only if memory permits, substitute b5 for b1. Avoid concurrent builds.
   The b1 replay reads the batch-five file one crop at a time. The reported
   warm compute time repeats the last resident input and excludes preprocessing,
   copies and synchronization overhead. Compare it with the 666.67 ms interval
   while reserving time for all other stages. It is not live pipeline latency.

Full logs are under results/benchmarks. Strict FP32 comparisons return exit 1
above 1e-5 maximum absolute error. FP16 uses --measure-only, which still reports
the FP32 comparison but makes no FP16 accuracy claim. Operational errors return
nonzero in either mode. A strict mismatch retains the candidate in the run
directory for diagnosis. For a repeat without rebuilding, use e.g.
`./build/edgevio --validate-i3d-b1 --engine models/engines/i3d_rgb_b1_fp16.engine --measure-only`.

## Phase 2.3 — Five-crop CUDA preprocessing

Build with ./scripts/build.sh and run ./scripts/validate_cuda_preprocess.sh on
the GPU host. The fixture is a packed chronological RGB8 clip [16,346,640,3].
The host test compares every FP32 element with input_b5.bin. The GPU test
uses the same sampling tables and fixed-point arithmetic, writes directly into
the TensorRT rgb_clip binding, and checks packed pixels and embeddings separately.
The FP16-enabled engine still takes FP32 inputs. A pixel mismatch fails either run.

VideoPreprocess accepts packed RGB8, with one width and height per instance.
Recreate it on resolution changes. Upload once per snippet and keep host storage
alive until transfer completes. Use the engine stream for packing. For batch one,
pack crops 0 to 4 in order, enqueue and consume each embedding before reusing the
binding. For a batch-five plan use --validate-cuda-i3d-b5. Only validation copies
the packed clip back for comparison. Warm packing timing excludes uploads, readback,
I3D execution and decoding. MJPEG decoding, stride handling, conversion to RGB and
24 FPS sampling must happen upstream. No frame-rate guarantee is implied.
