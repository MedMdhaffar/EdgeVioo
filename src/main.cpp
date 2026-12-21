#include "edgevio/hlc_detector.hpp"
#include "edgevio/video_preprocess.hpp"
#include <algorithm>
#include <numeric>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

#include <sstream>

namespace {
using namespace edgevio;
using Floats = std::vector<float>;
constexpr size_t clip = crop_elements;
const std::string rgb = "data/reference/i3d/";
const std::string base = "models/original/XDVioOriginalModel/five_crop_results/";

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// Only the known little-endian, contiguous NumPy v1 feature fixture needs a header.
Floats load(const std::string& path, size_t count, bool npy = false) {
    std::ifstream f(path, std::ios::binary);
    require(bool(f), "Missing " + path);
    if (npy) {
        unsigned char h[10]{};
        f.read(reinterpret_cast<char*>(h), 10);
        require(f && std::string(reinterpret_cast<char*>(h), 8) ==
                std::string("\x93NUMPY\x01\x00", 8), "Expected npy v1");
        std::string header(h[8] + 256 * h[9], ' ');
        f.read(header.data(), header.size());
        for (auto field : {"'descr': '<f4'", "'fortran_order': False", "'shape': (5, 63, 1152)"})
            require(header.find(field) != std::string::npos, "Unexpected npy layout");
    }
    Floats data(count);
    f.read(reinterpret_cast<char*>(data.data()), count * sizeof(float));
    require(f && f.peek() == EOF, "Incorrect length: " + path);
    for (float v : data) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite tensor");
    return data;
}

struct Scores { double saved, cpu, gpu; };
std::vector<Scores> references() {
    std::ifstream f("results/hlc_validation.csv");
    std::string line;
    std::getline(f, line);
    require(line.substr(0, line.find('\r')) == "snippet,reference,cpu,cuda", "Missing or invalid HLC CSV");
    std::vector<Scores> rows;
    while (std::getline(f, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        size_t index;
        Scores y{};
        require((row >> index >> y.saved >> y.cpu >> y.gpu) && index == rows.size()
                && std::isfinite(y.saved) && std::isfinite(y.cpu) && std::isfinite(y.gpu)
                && std::abs(y.cpu-y.gpu) <= 1e-5, "Invalid reference row");
        rows.push_back(y);
    }
    require(rows.size() == 63, "Expected 63 references");
    return rows;
}

Features gather(const Floats& x, size_t t) {
    Features frame;
    for (size_t c = 0; c < 5; ++c)
        std::copy_n(x.data() + (c * 63 + t) * 1152, 1152, frame.data() + c * 1152);
    return frame;
}

struct Errors {
    double sum{}, squared{}, worst{};
    size_t n{}, index{};
    void add(double got, double expected) {
        double error = std::abs(got - expected);
        require(std::isfinite(error), "Nonfinite comparison");
        sum += error;
        squared += error * error;
        if (error > worst) { worst = error; index = n; }
        ++n;
    }
    void print(const std::string& name) const {
        std::cout << name << " n=" << n << " mean_abs=" << sum/n
                  << " rmse=" << std::sqrt(squared/n) << " max_abs=" << worst
                  << " worst_index=" << index << '\n';
    }
};

double hlc(const std::string& path) {
    auto x = load(base + "video_model_input_5crop.npy", 5*63*1152, true);
    auto y = references();
    HlcDetector detector(path);
    Errors cpu, saved, gpu;
    std::array<Logits,63> first{};
    double total = 0, wall = 0;
    std::cout << "snippet,score,cpu,cuda,historical,gpu_ms\n";
    for (int pass = 0; pass < 3; ++pass) {
        detector.reset();
        for (size_t t = 0; t < y.size(); ++t) {
            auto start = std::chrono::steady_clock::now();
            auto input = gather(x, t);
            // Perturb one crop across the entire third replay.
            if (pass == 2) std::fill_n(input.begin(), 1152, 0.0f);
            float ms;
            auto logits = detector.step(input, ms);
            double score = scene_score(logits);
            if (pass) {
                for (int c = pass == 2 ? 1 : 0; c < 5; ++c)
                    require(std::abs(first[t][c]-logits[c]) <= 1e-5, "Reset or crop independence failed");
                continue;
            }
            first[t] = logits;
            cpu.add(score, y[t].cpu);
            saved.add(score, y[t].saved);
            gpu.add(score, y[t].gpu);
            total += ms;
            wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
            std::cout << t << ',' << score << ',' << y[t].cpu << ',' << y[t].gpu
                      << ',' << y[t].saved << ',' << ms << '\n';
        }
    }
    cpu.print("PyTorch CPU");
    gpu.print("PyTorch CUDA");
    saved.print("Historical (diagnostic)");
    std::cout << "Reset and crop isolation passed. Mean GPU ms=" << total/y.size() << " mean host step ms=" << wall/y.size() << '\n';
    return cpu.worst;
}

std::vector<unsigned char> rgb_fixture() {
    std::ifstream file(rgb+"frames_rgb.bin", std::ios::binary | std::ios::ate);
    std::vector<unsigned char> frames(16*346*640*3);
    require(file && file.tellg() == std::streamoff(frames.size()), "Invalid RGB fixture size");
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char*>(frames.data()), frames.size())), "RGB read failed");
    return frames;
}

void compare_pixels(const float* got, const float* expected, int crop) {
    size_t mismatches = 0;
    double worst = 0;
    for (size_t i = 0; i < clip; ++i) {
        if (!std::isfinite(got[i])) throw std::runtime_error("Nonfinite normalized pixel");
        if (got[i] != expected[i]) ++mismatches;
        worst = std::max(worst, std::abs(double(got[i])-expected[i]));
    }
    std::cout << "Crop " << crop << " mismatches=" << mismatches << "/" << clip
              << " max_abs=" << worst << '\n';
    require(mismatches == 0, "Preprocessing differs from OpenCV fixture");
}

void check_preprocess() {
    auto frames = rgb_fixture();
    std::ifstream file(rgb+"input_b5.bin", std::ios::binary);
    Floats got(clip), expected(clip);
    for (int crop = 0; crop < crop_count; ++crop) {
        require(bool(file.read(reinterpret_cast<char*>(expected.data()),clip*sizeof(float))),
                "Short reference tensor");
        pack_cpu(frames.data(), 640, 346, crop, got.data());
        compare_pixels(got.data(), expected.data(), crop);
    }
    require(file.peek() == EOF, "Excess reference data");
}

struct Timer {
    cudaEvent_t event{};
    Timer() { check_cuda(cudaEventCreate(&event), "Preprocessing event"); }
    ~Timer() { cudaEventDestroy(event); }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
};

double i3d(const std::string& path, int batch, bool preprocess) {
    Engine engine(path, {{"rgb_clip",true,{batch,3,16,224,224}},
                         {"rgb_features",false,{batch,1024}}});
    // Reuse one crop buffer on batch-1. Read all five crops only for batch-5.
    std::ifstream file(rgb+"input_b5.bin", std::ios::binary | std::ios::ate);
    require(file && file.tellg() == std::streamoff(5*clip*sizeof(float)), "Bad I3D input");
    file.seekg(0);
    Floats input(clip*batch), output(1024*batch);
    const auto expected = load(rgb+"output_b5.bin", 5*1024);
    std::vector<unsigned char> frames;
    std::unique_ptr<VideoPreprocess> packer;
    Timer start, stop;
    auto stream = engine.stream();
    auto* binding = engine.device_input("rgb_clip", input.size());
    if (preprocess) {
        frames = rgb_fixture();
        packer = std::make_unique<VideoPreprocess>(640, 346, stream);
        packer->upload(frames.data(), frames.size());
    }
    Errors all;
    double gpu_ms = 0;
    for (int crop = 0; crop < 5; crop += batch) {
        require(bool(file.read(reinterpret_cast<char*>(input.data()), input.size()*sizeof(float))),
                "Short crop read");
        if (packer) {
            // Launch into the exact binding consumed by enqueueV2 on this stream.
            packer->pack(crop, batch, binding, input.size());
        } else {
            engine.upload("rgb_clip", input.data(), input.size());
        }
        engine.enqueue();
        engine.download("rgb_features", output.data(), output.size());
        float ms = engine.finish();
        gpu_ms += ms;
        if (packer) {
            // Diagnostic readback only, outside inference timing.
            Floats got(input.size());
            check_cuda(cudaMemcpy(got.data(), binding, got.size()*sizeof(float),
                                  cudaMemcpyDeviceToHost), "Read back packed clip");
            for (int b = 0; b < batch; ++b)
                compare_pixels(got.data()+b*clip, input.data()+b*clip, crop+b);
        }
        for (int b = 0; b < batch; ++b) {
            Errors errors;
            double dot = 0, xx = 0, yy = 0;
            for (int i = 0; i < 1024; ++i) {
                double a = output[b*1024+i], y = expected[(crop+b)*1024+i];
                errors.add(a,y);
                all.add(a,y);
                dot += a*y;
                xx += a*a;
                yy += y*y;
            }
            require(xx > 0 && yy > 0, "Zero embedding");
            errors.print("Crop " + std::to_string(crop+b));
            std::cout << "cosine=" << dot/std::sqrt(xx*yy) << '\n';
        }
    }
    all.print("All crops");
    std::cout << "First five crops GPU ms=" << gpu_ms << " (includes cold start)\n";
    if (packer) {
        // Time packing alone after validation, without host uploads or readback.
        check_cuda(cudaEventRecord(start.event, stream), "Pack start");
        for (int trial = 0; trial < 10; ++trial)
            for (int c = 0; c < 5; c += batch)
                packer->pack(c, batch, binding, input.size());
        check_cuda(cudaEventRecord(stop.event, stream), "Pack stop");
        check_cuda(cudaEventSynchronize(stop.event), "Pack completion");
        float elapsed;
        check_cuda(cudaEventElapsedTime(&elapsed, start.event, stop.event), "Pack time");
        std::cout << "Mean CUDA five-crop packing ms (resident RGB)=" << elapsed/10 << '\n';
    }
    // Reuse the last real input to isolate compute. Each sample covers five crops.
    std::vector<double> times;
    for (int trial = -2; trial < 10; ++trial) {
        double elapsed = 0;
        for (int c = 0; c < 5; c += batch) {
            engine.enqueue();
            elapsed += engine.finish();
        }
        if (trial >= 0) times.push_back(elapsed);
    }
    std::sort(times.begin(), times.end());
    std::cout << "Warm five-crop GPU ms (resident input, 10 trials) mean="
              << std::accumulate(times.begin(), times.end(), 0.0)/times.size()
              << " median=" << (times[4]+times[5])/2 << " max=" << times.back() << '\n';
    return all.worst;
}

void fixtures() {
    auto x = load(base+"video_model_input_5crop.npy", 5*63*1152, true);
    references();
    for (size_t t = 0; t < 63; ++t) {
        auto row = gather(x,t);
        for (size_t c = 1; c < 5; ++c)
            require(std::equal(row.begin()+1024, row.begin()+1152, row.begin()+c*1152+1024),
                    "Audio mismatch across crops");
    }
    for (std::string name : {"input", "output"}) {
        size_t count = name == "input" ? clip : 1024;
        auto one = load(rgb+name+"_b1.bin", count);
        auto five = load(rgb+name+"_b5.bin", count*5);
        require(std::equal(one.begin(), one.end(), five.begin()), "Center crop mismatch");
    }
    std::cout << "63 fused snippets and I3D center crop verified\n";
}
}

int main(int argc, char** argv) try {
    std::cout << std::setprecision(10);
    std::string cmd = argc > 1 ? argv[1] : "--help";
    if (argc <= 2 && cmd == "--help") {
        std::cout << "edgevio --version | --check-fixtures | --check-preprocess | --validate-hlc|--validate-i3d-b1|"
                     "--validate-i3d-b5|--validate-cuda-i3d-b1|--validate-cuda-i3d-b5 --engine FILE [--measure-only]\n";
        return 0;
    }
    if (argc == 2 && cmd == "--version") { std::cout << "EdgeVio 0.1.0\n"; return 0; }
    if (argc == 2 && cmd == "--check-fixtures") { fixtures(); return 0; }
    if (argc == 2 && cmd == "--check-preprocess") { check_preprocess(); return 0; }
    bool measure = argc == 5 && std::string(argv[4]) == "--measure-only";
    require((argc == 4 || measure) && std::string(argv[2]) == "--engine", "Try --help");
    double error;
    if (cmd == "--validate-hlc") error = hlc(argv[3]);
    else if (cmd == "--validate-i3d-b1" || cmd == "--validate-i3d-b5")
        error = i3d(argv[3], cmd.back()-'0', false);
    else if (cmd == "--validate-cuda-i3d-b1" || cmd == "--validate-cuda-i3d-b5")
        error = i3d(argv[3], cmd.back()-'0', true);
    else throw std::runtime_error("Unknown mode");
    std::cout << "FP32 target 1e-5: " << (error <= 1e-5 ? "PASS" : "OUTSIDE")
              << (measure ? " (measurement only)" : "") << '\n';
    return measure || error <= 1e-5 ? 0 : 1;
} catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << '\n';
    return 2;
}
