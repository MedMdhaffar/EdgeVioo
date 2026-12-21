# Phase 2.1 — RGB-I3D export

## Source and model contract

The original implementation is `models/original/XDVioOriginalModel/run_five_crop_inference.py` and `extract_five_crop_features.py`. The nested `video_features` directory in this checkout is empty. The matching source and checkpoint were located under `/mnt/d/tutorés/XDVioDet/XDVioOriginalModel/video_features`. The checkpoint SHA-256 is `9729d6f029170c682ffe8d57ddda2ead49cf232297db7b7bdec0fa316fe6764a`, matching the existing inventory.

`tools/export/i3d_rgb.py` loads the complete original `I3D(num_classes=400, modality="rgb")` state dictionary strictly, copies the model, removes its classification modules and delegates to the original `features=True` forward path in evaluation mode. The retained feature path includes the original averaging and squeezes. The source and historical outputs reside in their existing directories.

| Parameters | Count | FP32 bytes | FP16 bytes |
|---|---:|---:|---:|
| Complete model | 12,697,264 | 50,789,056 | 25,394,528 |
| Feature extractor | 12,287,264 | 49,149,056 | 24,574,528 |
| Classification head | 410,000 | 1,640,000 | 820,000 |

These counts exclude nonparameter buffers, activation memory and TensorRT workspace. The feature network contains 57 Conv3D operations, 57 batch-normalization stages, 57 ReLUs, 13 MaxPool3D operations, nine inception concatenations and one AvgPool3D. The Conv3D kernels comprise one 7×7×7 stem, nineteen 3×3×3 convolutions and thirty-seven 1×1×1 convolutions. The first convolution has stride 2 on all three axes, and subsequent convolutions have stride 1. The exported convolution weights and biases include folded batch normalization.

| Stage | Channels | Time | Height × width |
|---|---:|---:|---:|
| Input | 3 | 16 | 224 × 224 |
| Conv3d_1a | 64 | 8 | 112 × 112 |
| MaxPool3d_2a | 64 | 8 | 56 × 56 |
| Conv3d_2c | 192 | 8 | 56 × 56 |
| MaxPool3d_3a | 192 | 8 | 28 × 28 |
| Mixed_3c | 480 | 8 | 28 × 28 |
| MaxPool3d_4a | 480 | 4 | 14 × 14 |
| Mixed_4f | 832 | 4 | 14 × 14 |
| MaxPool3d_5a | 832 | 2 | 7 × 7 |
| Mixed_5c | 1024 | 2 | 7 × 7 |
| AvgPool3d, kernel (2,7,7), stride 1 | 1024 | 1 | 1 × 1 |

The two spatial squeezes operate on axis 3 in succession, and the final temporal average operates on axis 2, producing `[B,1024]`.

## Preprocessing and CUDA reference

The historical City of God video was recovered at `/home/mohamed/tutorés/XDVioDet/XDVioOriginalModel/Abuse_City.of.God.2002___00-37-20_00-38-02_label_B5-0-0.mp4`. Its SHA-256 is `dbe6e7ff1cabd782df2c542fc15f412622943d6e4b886432ae69e2946215264e`. The reference uses the first sixteen consecutive frames of that video after 24 FPS normalization (`ffmpeg -vf fps=24 -an -c:v ffv1`), with frames decoded in chronological order by OpenCV. The original file replay waits for a 17th frame before emitting each complete snippet, and its lookahead frame is excluded from the current snippet.

The decoded frame size is 640 × 346 pixels (width × height). Convert BGR from OpenCV to RGB and retain uint8 before the spatial work. The artifact `frames_rgb` has shape `[16,346,640,3]` and the innermost elements are R, G, B. The original resize uses `scale = 256 / min(height,width)`, then `max(256,int(round(dimension*scale)))` on each dimension. Python `round` uses ties-to-even. For this video the resized frame is 474 × 256. If its dimensions already match the target, the resize is bypassed.

Use `cv2.resize` with `(new_width,new_height)` and `cv2.INTER_LINEAR` on the uint8 RGB frame. Its bilinear sampling uses the half-pixel mapping `(dst+0.5)*src_size/dst_size-0.5` with replicated edge samples. The uint8 implementation uses quantized interpolation coefficients and integer rounding/saturation, which can differ by one byte from floating-point bilinear interpolation. CUDA validation should reproduce the saved tensors, including the uint8 rounding step before normalization. The reference OpenCV version is 4.10.0.

Crop coordinates use `(y,x)` in the resized frame, with 224 × 224 elements and exclusive end positions. Center offsets use integer floor division on the remaining margin.

| Crop index | Crop | y | x |
|---:|---|---:|---:|
| 0 | Center | 16 | 125 |
| 1 | Top-left | 0 | 0 |
| 2 | Top-right | 0 | 250 |
| 3 | Bottom-left | 32 | 0 |
| 4 | Bottom-right | 32 | 250 |

Convert cropped bytes to FP32, multiply by `float32(2.0/255.0)`, then subtract `1.0f` as a separate operation. Disable fused multiply-subtract if bitwise preprocessing parity is required. The input is contiguous NCTHW, with crop as N and temporal indices 0 through 15 at 24 FPS. The linear FP32 element index is `((((n*3+c)*16+t)*224+y)*224+x)`. For decoded frames the byte offset is `((t*346+y)*640+x)*3+c`. The utility independently executes the original preprocessing functions and checks exact equality against its input tensor.

| File stem (each `.npy` and `.bin`) | Shape | Type | Raw bytes |
|---|---|---|---:|
| frames_rgb | [16,346,640,3] | uint8 RGB | 10,629,120 |
| input_b1 | [1,3,16,224,224] | float32 | 9,633,792 |
| input_b5 | [5,3,16,224,224] | float32 | 48,168,960 |
| output_b1 | [1,1024] | float32 | 4,096 |
| output_b5 | [5,1024] | float32 | 20,480 |

The raw binaries are contiguous little-endian arrays without headers. The NumPy files contain the same arrays with NumPy format headers. `input_b1` is precisely `input_b5[0:1]`. Reference embeddings use PyTorch CUDA with TF32 disabled. Compare one center crop, then all five crops independently using the batch-1 engine and finally the batch-5 engine if feasible. Check preprocessing against input binaries before comparing output binaries.

## Export and TensorRT assessment

Both exports use opset 11, ONNX IR 6, embedded FP32 initializers and static bindings.

| Model | rgb_clip (FP32) | rgb_features (FP32) | Bytes |
|---|---|---|---:|
| i3d_rgb_b1.onnx | [1,3,16,224,224] | [1,1024] | 49,170,368 |
| i3d_rgb_b5.onnx | [5,3,16,224,224] | [5,1024] | 49,170,368 |

The original padding is static TensorFlow-style zero padding, with total pad per axis `max(kernel - stride,0)`, split into floor-half before and the remainder after. In the original implementation symmetric convolution padding is represented directly by Conv3D attributes and asymmetric padding uses ConstantPad3d. MaxPool3D always uses explicit zeros and `ceil_mode=True`.

The legacy exporter initially produces constant Slice/Reshape calculations for 3D Pad. ONNX Runtime's basic optimization folds these expressions, folds the asymmetric stem convolution padding into the Conv attributes and folds batch normalization. The export utility then eliminates explicit pooling Pad nodes by using each MaxPool's native asymmetric padding attributes. Every pooling input is nonnegative by construction (ReLU, MaxPool or concatenation of those outputs). Each pooling window contains a valid activation, so zeros and implicit negative-infinity padding yield the same maximum. Static spatial and temporal dimensions also make each padded window calculation exactly divisible by stride; `ceil_mode=0` therefore preserves all output dimensions. The utility verifies these conditions on the inferred graph before applying the transformation.

Final graph inventory for each file is Conv (57), Relu (57), MaxPool (13), Concat (9), AveragePool (1), Squeeze (2), ReduceMean (1). Each Conv has 3D kernels; the first uses pads `[2,2,2,3,3,3]` in D/H/W begin/end order. For the first two pools the pads are `[0,0,0,0,1,1]`; the 4a pool uses `[0,0,0,1,1,1]`; all mixed-pool branches use `[1,1,1,1,1,1]`, and the 5a pool uses zero padding. No standalone Pad, Slice, Reshape or dynamic shape operators remain. The only initializers are FP32 convolution weights and biases (114 tensors).

The ONNX-TensorRT release history records generic 2D padding support in TensorRT 8.0 and later ND Pad support, so native convolution/pooling attributes reduce parser exposure to explicit 5D Pad. TensorRT 8.0.1 still needs on-device verification of asymmetric 3D convolution and pooling, 3D average pooling, Squeeze and ReduceMean, along with tactic selection and available shared memory. [ONNX-TensorRT release history](https://github.com/onnx/onnx-tensorrt/blob/main/docs/Changelog.md).

The batch-1 graph is the priority for sequential five-crop processing. Build and verify engine bindings and output embeddings on the actual Nano before judging TensorRT compatibility. Keep FP32 initializers and let the target builder choose FP16 tactics when requested.

## Reproduction

From the project root on the WSL2 machine with the `ml` environment active and GPU visibility available:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
SOURCE='/mnt/d/tutorés/XDVioDet/XDVioOriginalModel/video_features'
VIDEO="$HOME/tutorés/XDVioDet/XDVioOriginalModel/Abuse_City.of.God.2002___00-37-20_00-38-02_label_B5-0-0.mp4"
python -m tools.export.export_i3d_onnx --source "$SOURCE" --batch 1
python -m tools.export.export_i3d_onnx --source "$SOURCE" --batch 5
python -m tools.validation.validate_i3d --source "$SOURCE" --video "$VIDEO" --historical --warmup 5 --iterations 20
sha256sum -c data/reference/i3d/SHA256SUMS
```

For a different representative video, pass its path with `--video` and omit `--historical`. The validator writes `data/reference/i3d/manifest.json`, all paired artifacts and the root-relative SHA256SUMS. It reports comparison failures through a nonzero exit code while saving the measured results.

Transfer from this repository root when ready, after creating the remote destination directories:

```bash
ssh nvidia@100.121.106.20 'mkdir -p ~/violence-detection-jetson/models/onnx ~/violence-detection-jetson/data/reference'
scp models/onnx/i3d_rgb_b1.onnx models/onnx/i3d_rgb_b5.onnx nvidia@100.121.106.20:~/violence-detection-jetson/models/onnx/
scp -r data/reference/i3d nvidia@100.121.106.20:~/violence-detection-jetson/data/reference/
ssh nvidia@100.121.106.20 'cd ~/violence-detection-jetson && sha256sum -c data/reference/i3d/SHA256SUMS'
```

## Executed numerical validation

Environment used for these runs was the NVIDIA GeForce RTX 2050 (4096 MiB VRAM), PyTorch 2.12.1+cu126, CUDA 12.6, ONNX 1.24.0, ONNX Runtime 1.32.0 and OpenCV 4.10.0. Both exported models pass the ONNX full checker and static binding checks. A second complete export with the final utility produced byte-identical ONNX files for both batch sizes (matching SHA-256 digests). PyTorch used CUDA and inference mode with CUDA matmul and cuDNN TF32 disabled. ONNX Runtime used its CPU execution provider with four intra-op threads. All comparisons use absolute tolerance `1e-5`.

| Comparison | Max absolute error | Mean absolute error | RMSE | Minimum cosine | Status |
|---|---:|---:|---:|---:|---|
| Original PyTorch vs wrapper (five crops) | 0 | 0 | 0 | 1.000000 | Pass |
| Sequential vs batched PyTorch | 0 | 0 | 0 | 1.000000 | Pass |
| ONNX batch-1 vs sequential PyTorch (all five crops) | 4.292e-6 | 3.500e-7 | 5.283e-7 | 1.000000 | Pass |
| ONNX batch-5 vs original PyTorch | 4.202e-6 | 3.494e-7 | 5.271e-7 | 1.000000 | Pass |
| ONNX sequential vs batched | 3.725e-7 | 1.935e-8 | 3.327e-8 | 1.000000 | Pass |
| Strict FP32 replay vs historical embeddings (63 snippets × 5 crops) | 5.954e-3 | 3.108e-4 | 4.724e-4 | 0.999996707 | Fail |

The initial batch-1 graph with explicit Pad and the final graph with pooling attributes were additionally compared with ONNX Runtime optimizations disabled. The five real crops and a deterministic uniform random input in [-1,1] (NumPy seed 42) had maximum and mean absolute error of zero. The final batch-5 result also meets the target when compared against the original PyTorch mathematical path. The final reference tensors were saved from the new strict FP32 execution to preserve pairing with the actual decoded frames.

For history, all 322,560 embedding elements (5 crops × 63 snippets × 1024 channels) were compared. The worst difference occurs at crop 1 (top-left), snippet 34, feature index 859 (zero-based). Per-crop values are in the manifest.

| Crop | Historical maximum absolute error | Historical mean absolute error |
|---|---:|---:|
| Center | 4.453e-3 | 3.282e-4 |
| Top-left | 5.954e-3 | 3.121e-4 |
| Top-right | 3.593e-3 | 2.911e-4 |
| Bottom-left | 5.596e-3 | 3.119e-4 |
| Bottom-right | 4.694e-3 | 3.109e-4 |

A first-snippet diagnostic enabled cuDNN TF32 temporarily, reducing the historical maximum error from 3.131e-3 to 1.130e-3 and mean absolute error from 2.630e-4 to 1.122e-4. This indicates precision settings contribute to the discrepancy. The first sixteen RGB frames produced by FFmpeg 7.0.2 (the training repository's bundled binary) and FFmpeg 8.0.1 were byte-identical when decoded by the current OpenCV. The original NumPy stacking also produces a non-contiguous PyTorch tensor with element strides `(2408448,16,1,10752,48)`. On this RTX 2050, that tensor and the contiguous deployment tensor gave identical strict FP32 embeddings (maximum absolute error zero), and their historical comparison errors were identical in both strict and TF32 diagnostic runs. The residual historical difference remains unresolved because the exact original runtime, kernel selection and normalized input tensors were not recorded. Historical arrays are preserved, and the strict threshold was retained.

The validation command returned a nonzero status because the historical comparison failed. All current paired-reference and ONNX checks passed. Exact machine-readable results, tensor shapes, crop coordinates and input/checkpoint identities are in `data/reference/i3d/manifest.json`.

## CUDA performance measurements

Two runs were measured using PyTorch CUDA events, five warmup iterations and twenty timed iterations per workload. Each timing ends with event synchronization. The model and the five-crop input tensor were already resident on the GPU before timing. Batch-1 uses a view of the first crop of that tensor; therefore its measured peak includes the other preallocated input crops. Sequential five-crop inference loops over five batch-1 views, while batched execution forwards the entire tensor once. The benchmark excludes preprocessing and transfers. Peak allocated and reserved bytes are PyTorch allocator statistics after warmup, including model storage, input storage, activation memory and cached allocator blocks as applicable. They do not include external CUDA context or non-PyTorch allocation overhead.

| Run | Workload | Mean ms | Median ms | P95 ms | Peak allocated MiB | Peak reserved MiB |
|---|---|---:|---:|---:|---:|---:|
| Initial | Batch-1 | 62.94 | 61.35 | 68.57 | 160.82 | 182.00 |
| Initial | Sequential five crops | 348.35 | 348.56 | 351.13 | 160.83 | 182.00 |
| Initial | Batch-5 | 500.97 | 428.07 | 645.26 | 432.07 | 540.00 |
| Final | Batch-1 | 305.10 | 303.53 | 314.35 | 160.82 | 182.00 |
| Final | Sequential five crops | 1524.21 | 1526.05 | 1527.61 | 160.83 | 182.00 |
| Final | Batch-5 | 1387.07 | 1389.36 | 1391.08 | 432.07 | 540.00 |

The two runs show substantial timing variation under WSL2. GPU clock, temperature and host power state were not logged, so the cause cannot be established. The final run is recorded in the reference manifest and the initial results in `results/i3d_initial_manifest.json`. The memory measurements were identical between runs. Retained model parameter storage is 46.87 MiB FP32 or 23.44 MiB FP16. Measure performance and actual shared-memory usage separately on the Nano.

## Phase status

The two exports, the paired Jetson reference artifacts, their checksums, and the reproducible utilities are ready for transfer. The paired numerical target passed. Strict historical parity remains open, as does TensorRT 8.0.1 parser and runtime verification on Jetson Nano.

The existing HLC CPU regression was also rerun against the original saved fused inputs using `python -m tools.validation.validate_hlc --reference-root models/original/XDVioOriginalModel --device cpu`. Standalone versus original and streaming versus full-sequence crop probabilities matched exactly, including reset/replay. Independent crop history maximum error was 2.384e-7. The pre-existing saved causal-score comparison returned maximum error 9.590e-5 and mean error 1.528e-5 (worst snippet 34), exceeding its historical tolerance. This run uses the saved fused features and provides an HLC regression baseline. Phase 2.1 changes only visual-feature preparation.
