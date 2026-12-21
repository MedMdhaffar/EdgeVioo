# EdgeVio on Jetson Nano

Deploy a trained XDVioDet MIX2 checkpoint for live audiovisual violence scoring with C++17, TensorRT and DeepStream. The C++ executable replays HLC and RGB-I3D reference tensors with TensorRT and CUDA. Live sources are pending.

**Start with the [development guide and seven-day plan](docs/DEVELOPMENT.md).**

Run these commands over SSH from the project root.

```bash
cd ~/violence-detection-jetson
./scripts/build.sh
./build/edgevio --help
./scripts/preflight.sh hlc
./scripts/preflight.sh full
```

The build uses one compiler process by default and runs CTest. The HLC inventory checks the detector, reference inputs and online scores. The full inventory also checks the feature extractors and saved intermediate outputs. Missing required files return a nonzero status. Hardware and tool listings are informational.

Keep private recordings and new engine builds local. Run the inventory after cloning.

## Jetson GPU replay

Use a host terminal with GPU access from the repository root after building.
See [Phase 1.6 and 2.2](docs/DEVELOPMENT.md#jetson-replay) for interpretation.

```bash
./scripts/replay_hlc.sh
./scripts/build_i3d_engine.sh b1 fp16
./scripts/build_i3d_engine.sh b1 fp32
```
