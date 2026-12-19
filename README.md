# EdgeVio on Jetson Nano

Deploy a trained XDVioDet MIX2 checkpoint for live audiovisual violence scoring with C++17, TensorRT and DeepStream. The current executable is a build scaffold. It does not load models, access sensors or produce predictions.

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

Original repositories, model binaries, recordings and generated outputs stay local. A fresh clone needs the external files described in the guide.
