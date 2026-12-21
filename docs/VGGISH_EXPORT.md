# Phase 3.1 — VGGish export

## Source and model contract

The audiovisual training implementation is `models/original/XDVioOriginalModel/features.py` and `run_five_crop_inference.py`. The original audio frontend and checkpoint are in the restored `video_features/models/vggish/` directory. The checkpoint `vggish-10086976.pth` matches SHA-256 `10086976245803799d9194e9a73d9b6c1549c71d1b80106f5cade5608a561f4b`.

`tools/export/export_vggish_onnx.py` imports and calls the original `make_vggish()` function, which strictly loads the complete checkpoint using `load_state_dict` (strict mode is the PyTorch default). The standalone wrapper retains its convolutional and fully connected modules and reproduces the original forward sequence in evaluation mode. The result is the raw nonnegative 128-dimensional embedding from the final ReLU. The upstream VGGish feature utility also contains waveform framing and PCA postprocessing paths, but the trained MIX2 path uses `features.py` and its aligned raw embeddings directly.

| Stage | Output shape (batch one) |
|---|---|
| Input log-mel patch | [1,1,96,64] |
| Conv 1 (3×3, stride 1, pad 1), ReLU | [1,64,96,64] |
| MaxPool 1 (2×2, stride 2) | [1,64,48,32] |
| Conv 2, ReLU | [1,128,48,32] |
| MaxPool 2 | [1,128,24,16] |
| Conv 3, Conv 4 with ReLU | [1,256,24,16] |
| MaxPool 3 | [1,256,12,8] |
| Conv 5, Conv 6 with ReLU | [1,512,12,8] |
| MaxPool 4 | [1,512,6,4] |
| Original transpose(1,3), transpose(1,2) | [1,6,4,512] |
| Contiguous flatten | [1,12288] |
| FC 1, ReLU | [1,4096] |
| FC 2, ReLU | [1,4096] |
| FC 3, ReLU | [1,128] |

The transpose sequence is equivalent to NCHW → NHWC. Flattening uses time, mel-frequency, channel order with channel fastest. The first dense layer weights have shape [4096,12288]. The second and third dense layers have weights [4096,4096] and [128,4096]. All convolutions use bias, 3×3 kernels, stride 1 and one-cell zero padding. The four max pools have 2×2 kernels, stride 2, zero explicit padding and floor output dimensions.

| Parameters | Count | FP32 bytes | Theoretical FP16 bytes |
|---|---:|---:|---:|
| Total | 72,141,184 | 288,564,736 | 144,282,368 |
| Fully connected | 67,641,472 | 270,565,888 | 135,282,944 |
| First fully connected layer alone | 50,335,744 | 201,342,976 | 100,671,488 |
| Convolutional | 4,499,712 | 17,998,848 | 8,999,424 |

Total weight storage is 275.20 MiB FP32 or 137.60 MiB FP16. The first fully connected layer alone uses 192.02 MiB of FP32 weights and biases. Fully connected layers contain approximately 93.76% of parameters.

## Audio preprocessing and C++ reference

The original recovered City of God clip is `/home/mohamed/tutorés/XDVioDet/XDVioOriginalModel/Abuse_City.of.God.2002___00-37-20_00-38-02_label_B5-0-0.mp4`, SHA-256 `dbe6e7ff1cabd782df2c542fc15f412622943d6e4b886432ae69e2946215264e`. Its audio stream is AAC, 48 kHz and six channels. The stream starts at 0.062 seconds according to FFprobe. The original decoder uses the following arguments, with no explicit resampling filter, channel mixing matrix, amplitude gain or timestamp offset adjustment.

```bash
ffmpeg -hide_banner -loglevel error -i "$VIDEO" -map 0:a:0 -ac 1 -ar 16000 -f f32le -c:a pcm_f32le pipe:1
```

The returned samples are little-endian IEEE float32 PCM, already downmixed and resampled by FFmpeg. The Python frontend reads the bytes directly with `np.frombuffer(..., dtype='<f4')`. There is no peak normalization, clipping or extra division. For an equivalent signed 16-bit capture source, conversion uses `sample / 32768.0f` (−32768 maps to −1, +32767 to approximately +0.9999695). The reference file path decodes directly to float32 and avoids an intermediate signed-16-bit quantization. The first emitted PCM sample is sample index zero in the reference timeline. FFmpeg's default downmix and resampling behavior is part of file-replay parity.

Load the original `five_crop_results/timestamps_ms.npy` as float64. For each timestamp `t`, compute the exclusive sample end as `end = int(round(float(t)*16000/1000.0))`, using Python's nearest-even rounding. Gather the half-open interval `[end-15600,end)`. Initialize the whole 15,600-sample float32 segment to zeros and copy the intersection with `[0,waveform_length)` into its corresponding position. This pads missing startup history on the left and missing end-of-file samples on the right. The 63 snippets end at 666.6667 ms through 42,000 ms, corresponding to sample indices 10,667 through 672,000. The first window begins at −4,933 and therefore has 4,933 leading zero samples. The second window ends at 21,333 and requires no startup padding. Use original timestamp arithmetic each time so accumulated rounding cannot drift.

Every waveform window is converted as follows, directly matching the restored `mel_features.py`.

| Property | Value |
|---|---|
| Sampling rate | 16,000 Hz |
| Window support | 15,600 samples (975 ms) |
| Number of STFT frames | 96 |
| STFT frame width | 400 samples (25 ms) |
| STFT hop | 160 samples (10 ms) |
| FFT length | 512 (next power of two ≥ 400) |
| FFT convention | Real FFT, unnormalized forward transform, 257 nonredundant bins |
| Window | Periodic Hann, `0.5 - 0.5*cos(2*pi*n/400)` for n=0…399 |
| Spectrum | Complex magnitude `abs(rfft(...))` |
| Mel bands | 64 |
| Frequency limits | 125–7500 Hz |
| Log | Natural logarithm of mel magnitude plus 0.01 |

Frame `i` begins at sample `160*i` within the aligned window. Use the 400 windowed samples, then zero-pad to 512 for the real FFT. No centered STFT padding is applied. The last frame starts at offset 15,200 and ends at offset 15,600. There is no power squaring, FFT normalization, pre-emphasis or dB conversion. FFT bin `k` is `k*16000/512` Hz.

The HTK mel coordinate is `m(f)=1127*ln(1+f/700)`. Create 66 equally spaced edges from `m(125)` to `m(7500)`. For each band `b=0…63`, use edges `e[b]`, `e[b+1]`, `e[b+2]` as lower, center and upper. At each FFT bin mel coordinate `m`, its triangular weight is `max(0,min((m-e[b])/(e[b+1]-e[b]), (e[b+2]-m)/(e[b+2]-e[b+1])))`. Zero the entire DC row. The matrix shape is [257,64]. Multiply the [96,257] magnitude matrix by this matrix to produce [96,64], with no area or sum normalization. Add 0.01 then take `ln` elementwise. NumPy calculates the Hann coefficients, window multiplication, FFT and mel weights in float64 internally and casts the completed log-mel patches to float32, matching the original frontend. A CUDA/cuFFT implementation should compare against the supplied float32 patches before evaluating the network output.

The validator independently reconstructs each waveform window and calls the original mel function, then compares all 63 patches with `features.py:aligned_log_mel` for exact equality. Store packed NCHW patches `[63,1,96,64]` with the mel index fastest. The corresponding byte offset of a float is four times `((snippet*96+frame)*64+mel)`. Network inputs are one patch at a time `[1,1,96,64]`. Embeddings are `[63,128]` with one row per timestamp, shared across the five visual crops and concatenated after the 1024 RGB features to create the trained MIX2 input.

## ONNX export and target constraints

| Model | Input binding | Output binding | Bytes |
|---|---|---|---:|
| `vggish_b1.onnx` | `log_mel`, FP32 [1,1,96,64] | `audio_features`, FP32 [1,128] | 288,569,512 |

The final graph uses ONNX opset 11 and IR 6. All 18 initializers are embedded FP32 tensors. The six Conv, nine Relu, four MaxPool, one Transpose, one Flatten and three Gemm nodes form the complete graph. The two original transposes are combined into ONNX permutation `[0,2,3,1]`, followed by Flatten axis 1. All Gemm nodes use `transB=1`, `alpha=beta=1`, preserving the original linear weights and biases. Both ONNX full checking and strict shape inference passed. Waveform decoding and the mel frontend remain external to the graph.

The operator inventory avoids dynamic shape calculations and explicit padding operators. TensorRT 8.0.1 lists the relevant ONNX operator families, but actual parser compatibility, tactics and memory consumption need verification on the Nano. [TensorRT 8.0.1 support matrix](https://device.report/m/fdc3c989341832268f470d9eedeb2140902a777f2d2cf63d4555f64491ef97a7).

The principal deployment constraint is storage and temporary allocation for the dense layers. A 2 GB Nano must accommodate the OS, TensorRT parser/build copies, CUDA context, engine weights, tactics, activation buffers, I3D/HLC engines and the media pipeline. The nominal FP16 weight size assumes all parameters are stored in half precision, while the exported source ONNX remains FP32. Engine serialization, runtime allocation and builder peak memory can differ substantially from these figures. Build and validate one engine at a time on the Nano and record actual shared-memory consumption. Test FP32 and FP16 engine embedding errors independently before combining with I3D and HLC. No engine was built on WSL2.

## Reproduction and reference files

Run from the project root using the `ml` environment with GPU visibility available. The model exporter verifies checkpoint identity, static bindings, embedded weights and operator set before publishing the candidate. The validation command saves CPU strict FP32 embeddings with batch size one, checks both original and standalone PyTorch, compares historical audio separately, and attempts CUDA validation and benchmarking.

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ml
REF="$PWD/models/original/XDVioOriginalModel"
VIDEO="$HOME/tutorés/XDVioDet/XDVioOriginalModel/Abuse_City.of.God.2002___00-37-20_00-38-02_label_B5-0-0.mp4"
python -m tools.export.export_vggish_onnx --reference-root "$REF"
python -m tools.validation.validate_vggish --reference-root "$REF" --video "$VIDEO" --warmup 5 --iterations 20
sha256sum -c data/reference/vggish/SHA256SUMS
```

Use `--device cpu` for a CPU-only validation run. The default FFmpeg executable is the one in the active Python environment's bin directory. `--ffmpeg` allows an alternate executable for decoder diagnostics. CUDA ONNX Runtime is isolated in a subprocess to avoid native provider failures interrupting the other validation steps. The validator prints and stores the outcome of each comparison without changing the original assets.

| File stem | Shape | Type | Raw bytes |
|---|---|---|---:|
| waveform_windows | [63,15600] | little-endian FP32 | 3,931,200 |
| log_mel | [63,1,96,64] | little-endian FP32 | 1,548,288 |
| audio_features | [63,128] | little-endian FP32 | 32,256 |
| timestamps_ms | [63] | float64 NumPy | 504 data bytes |

The first three stems each have `.npy` and headerless `.bin` versions. Timestamps are preserved as `.npy`. `manifest.json` records the checkpoint/video/timestamp identities, environment, input shapes, frontend parameters, graph inventory, measured comparisons and benchmark. `SHA256SUMS` contains project-root-relative paths covering the ONNX model and all generated reference artifacts, excluding the checksum file itself. Binary round-trips are checked against the in-memory tensors before publication.

Transfer commands if needed in a later session, run from the project root. The current phase does not execute them.

```bash
ssh nvidia@100.121.106.20 'mkdir -p ~/violence-detection-jetson/models/onnx ~/violence-detection-jetson/data/reference'
scp models/onnx/vggish_b1.onnx nvidia@100.121.106.20:~/violence-detection-jetson/models/onnx/
scp -r data/reference/vggish nvidia@100.121.106.20:~/violence-detection-jetson/data/reference/
ssh nvidia@100.121.106.20 'cd ~/violence-detection-jetson && sha256sum -c data/reference/vggish/SHA256SUMS'
```

## Executed validation

The WSL2 machine used PyTorch 2.12.1+cu126 (CUDA 12.6), ONNX 1.24.0, ONNX Runtime 1.32.0, NumPy 2.3.5 and FFmpeg 8.0.1. The decoded mono waveform contained 672,427 samples and had absolute peak amplitude 0.20628679. The reconstructed 63 log-mel patches matched the original `aligned_log_mel` output exactly. Historical audio and timestamp hashes also match the repository inventory.

All 63 snippets (8,064 embedding values) were compared with TF32 disabled in PyTorch. The reference is original-equivalent standalone CPU FP32 inference with batch size one. ONNX Runtime CPU used four intra-op threads. The historical reference used the original default VGGish batch size of 16. Both batch sizes were evaluated independently. The target is maximum absolute embedding error ≤ 1e-5. Worst indices below are zero-based `(snippet,feature)`.

| Comparison | Maximum absolute error | Mean absolute error | RMSE | Minimum cosine | Worst index | Result |
|---|---:|---:|---:|---:|---|---|
| Standalone CPU vs original CPU | 0 | 0 | 0 | 1.000000000000 | (0,0) | Pass |
| Original batch16 vs batch1 | 1.550e-6 | 6.177e-8 | 1.328e-7 | 0.999999999999 | (26,93) | Pass |
| PyTorch CUDA vs CPU | 2.027e-6 | 9.232e-8 | 2.009e-7 | 0.999999999999 | (52,8) | Pass |
| ONNX Runtime CPU vs PyTorch CPU | 1.192e-6 | 6.250e-8 | 1.329e-7 | 1.000000000000 | (51,93) | Pass |
| CPU batch1 vs historical audio | 2.429e-6 | 1.145e-7 | 2.526e-7 | 0.999999999998 | (15,27) | Pass |
| Original CPU batch16 vs historical audio | 2.563e-6 | 1.099e-7 | 2.451e-7 | 0.999999999998 | (44,60) | Pass |
| CUDA batch1 vs historical audio | 2.742e-6 | 1.290e-7 | 2.819e-7 | 0.999999999997 | (22,73) | Pass |

The small batch-size and backend differences are within the original strict tolerance. Both the contemporary reference comparisons and historical embedding comparisons pass. The manifest includes exact maximum, mean, RMSE and minimum/mean cosine values for each comparison.

The installed ONNX Runtime GPU provider advertises CUDA support but failed during session initialization with a native segmentation fault. The initial attempt shared a process with PyTorch; a second attempt ran in an isolated process with the Conda CUDA libraries on its loader path and also failed before inference. `ldd` reported unresolved CUDA 13 cuBLAS/cuBLASLt/cuDART dependencies on the original loader path, while the Conda library directory contains CUDA 13 libraries and PyTorch uses CUDA 12.6. The isolated attempt resolved those missing library names but still crashed. A separate synthetic one-convolution ONNX graph reproduced the same session-initialization crash, confirming that the issue is not specific to the VGGish graph or its weight size. The exact native failure cause remains unconfirmed. ONNX Runtime CUDA validation therefore has no numerical result in this environment. PyTorch CUDA and ONNX Runtime CPU were both successful. No package or driver changes were made.

### Existing HLC causal regression

To quantify the audio change independently of visual extraction, the validator replaced only the audio columns of the saved MIX2 feature input with the newly generated embeddings, then used the existing HLC streaming and full-sequence helpers without changing any detector files.

| Score comparison (63 snippets) | Max absolute error | Mean absolute error | Result |
|---|---:|---:|---|
| New audio vs saved fused input | 2.831e-7 | 6.241e-8 | Pass |
| Startup (first four) vs saved fused input | 2.384e-7 | 1.788e-7 | Pass |
| New audio streaming vs full sequence | 0 | 0 | Pass |
| New audio reset/replay | 0 | 0 | Pass |
| Saved fused input vs historical causal scores | 9.590e-5 | 1.528e-5 | Fail |
| New audio vs historical causal scores | 9.602e-5 | 1.530e-5 | Fail |

The historical causal score discrepancy already exists with the saved input (worst snippet 34). The newly generated audio changes the causal score by at most 2.831e-7 and passes against the saved-input streaming baseline. This regression uses historical RGB embeddings; it does not measure complete live audiovisual pipeline behavior.

### CUDA benchmark

The batch-1 model was executed on an NVIDIA GeForce RTX 2050 (4 GB). Each run used five warmup iterations, synchronized CUDA events and twenty timed iterations. The model and one `[1,1,96,64]` patch were already resident on the GPU. Timing excludes waveform preprocessing, transfers and other pipeline stages. Allocated/reserved memory is the PyTorch allocator peak after warmup; external CUDA context and driver allocations are excluded.

| Run | Mean ms | Median ms | P95 ms | Peak allocated bytes | Peak reserved bytes |
|---|---:|---:|---:|---:|---:|
| Initial | 5.383 | 5.233 | 5.994 | 324,765,696 | 356,515,840 |
| Final | 8.771 | 8.639 | 9.264 | 324,765,696 | 356,515,840 |

Peak allocated memory was 309.72 MiB and peak reserved memory 340.00 MiB. The two runs showed latency variation even though allocator peaks were identical. The measurements are specific to the RTX 2050 and WSL2 environment. Nano performance and end-to-end memory consumption need on-device measurement.

## Phase status

The VGGish ONNX file, all requested reference arrays, the reference manifest and the reproducible scripts are ready. The original, standalone, CUDA PyTorch, CPU ONNX and historical audio comparisons all meet the 1e-5 target. The CUDA ONNX provider initialization issue is outstanding on this laptop, and TensorRT 8.0.1 engine validation remains a target-board task. No files were transferred or committed.
