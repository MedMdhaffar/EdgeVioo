# Repository Guidelines

## Project Structure & Module Organization

EdgeVio targets headless audiovisual violence scoring on Jetson Nano 2 GB using C++17, TensorRT and DeepStream. Read `docs/DEVELOPMENT.md` for the processing contract, reference assets and deployment milestones. The executable currently provides a CLI scaffold.

- `src/main.cpp` is the entry point. Place implementation in `src/video/`, `src/audio/`, `src/inference/`, `src/fusion/`, `src/pipeline/` or `src/monitoring/` according to responsibility.
- `include/edgevio/` contains public interfaces. Use `tools/export/` and `tools/validation/` for offline Python utilities.
- `tests/unit/` and `tests/integration/` hold component and replay tests. `benchmarks/` holds reproducible benchmark procedures.
- `configs/` contains reference checksums and runtime configuration. Local models, recordings, reference arrays and generated outputs belong in `models/`, `data/` and `results/`.

## Build, Test, and Development Commands

Run from the repository root, preferably over SSH on the target board.

- `./scripts/build.sh` configures a Release build, compiles and runs CTest. It defaults to one compiler job for the memory-constrained Nano.
- `./build/edgevio --help` displays the supported CLI options.
- `(cd build && ctest --output-on-failure)` reruns registered tests.
- `./scripts/preflight.sh hlc` checks detector assets and reference scores. Use `./scripts/preflight.sh full` to check the complete asset inventory.

Maintain compatibility with GCC 7.5, CMake 3.10.2, TensorRT 8.0.1 and DeepStream 6.0.

## Coding Style & Naming Conventions

Use C++17, four-space C++ indentation, two-space CMake indentation and descriptive `snake_case` filenames. Keep deployed code independent of Python. Resolve compiler warnings (`-Wall -Wextra -Wpedantic`). No dedicated formatter or linter is configured.

## Testing Guidelines

Register tests with CTest using descriptive `snake_case` names, following `scaffold_version` and `reject_unknown_option`. No coverage threshold is configured. Validate inference changes against all 63 saved causal scores, including startup and reset behavior. Document maximum and mean score error and reproduce comparisons with identical inputs.

## Commit & Pull Request Guidelines

Git history currently contains one short, lowercase commit subject. Use concise, descriptive subjects. For pull requests, summarize changes, link relevant issues and report build, test and hardware validation results when applicable. Include benchmark conditions for performance changes. Keep trained binaries, private recordings, credentials, build artifacts and local results out of Git.
