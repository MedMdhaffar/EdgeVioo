#include "edgevio/engine.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace edgevio {
void check_cuda(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

struct Logger final : nvinfer1::ILogger {
    void log(Severity level, const char* message) noexcept override {
        if (level <= Severity::kWARNING) std::cerr << message << '\n';
    }
};

struct Engine::State {
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> plan;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
    std::unordered_map<std::string, int> indices;
    std::vector<void*> device;
    std::vector<size_t> sizes;

    ~State() {
        if (stream) cudaStreamSynchronize(stream);
        context.reset();
        for (auto ptr : device) if (ptr) cudaFree(ptr);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        if (stream) cudaStreamDestroy(stream);
    }
    int index(const char* name, bool input, size_t count) const {
        int i = indices.at(name);
        if (plan->bindingIsInput(i) != input || sizes[i] != count)
            throw std::runtime_error(std::string("Wrong transfer for ") + name);
        return i;
    }
};

Engine::~Engine() = default;
Engine::Engine(const std::string& path, const std::vector<Binding>& spec)
    : s(std::make_unique<State>()) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0) throw std::runtime_error("Missing or empty: " + path);
    check_cuda(cudaSetDevice(0), "Select Jetson GPU");
    s->runtime.reset(nvinfer1::createInferRuntime(s->logger));
    if (!s->runtime) throw std::runtime_error("TensorRT runtime creation failed");
    {
        std::vector<char> data(static_cast<size_t>(file.tellg()));
        if (!file.seekg(0).read(data.data(), data.size())) throw std::runtime_error("Cannot read plan");
        s->plan.reset(s->runtime->deserializeCudaEngine(data.data(), data.size()));
    }
    if (!s->plan) throw std::runtime_error("Cannot deserialize " + path);
    auto& plan = *s->plan;
    if (plan.hasImplicitBatchDimension() || plan.getNbBindings() != int(spec.size()))
        throw std::runtime_error("Expected explicit batch and matching binding count");
    s->device.resize(spec.size());
    s->sizes.resize(spec.size());
    for (const auto& item : spec) {
        int i = plan.getBindingIndex(item.name);
        if (i < 0 || !s->indices.emplace(item.name, i).second ||
            plan.bindingIsInput(i) != item.input ||
            plan.getBindingDataType(i) != nvinfer1::DataType::kFLOAT ||
            plan.getBindingFormat(i) != nvinfer1::TensorFormat::kLINEAR ||
            plan.getLocation(i) != nvinfer1::TensorLocation::kDEVICE)
            throw std::runtime_error(std::string("Expected linear FP32 binding: ") + item.name);
        auto dims = plan.getBindingDimensions(i);
        if (dims.nbDims != int(item.shape.size())) throw std::runtime_error("Binding rank mismatch");
        size_t count = 1;
        for (int j = 0; j < dims.nbDims; ++j) {
            if (dims.d[j] <= 0 || dims.d[j] != item.shape[j])
                throw std::runtime_error(std::string("Shape mismatch: ") + item.name);
            count *= dims.d[j];
        }
        s->sizes[i] = count;
        check_cuda(cudaMalloc(&s->device[i], count * sizeof(float)), item.name);
    }
    s->context.reset(plan.createExecutionContext());
    if (!s->context) throw std::runtime_error("Context creation failed");
    check_cuda(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking), "stream");
    check_cuda(cudaEventCreate(&s->begin), "start event");
    check_cuda(cudaEventCreate(&s->end), "end event");
}

void Engine::upload(const char* name, const float* host, size_t count) {
    auto i = s->index(name, true, count);
    check_cuda(cudaMemcpyAsync(s->device[i], host, count * sizeof(float),
                               cudaMemcpyHostToDevice, s->stream), name);
}
void Engine::download(const char* name, float* host, size_t count) {
    auto i = s->index(name, false, count);
    check_cuda(cudaMemcpyAsync(host, s->device[i], count * sizeof(float),
                               cudaMemcpyDeviceToHost, s->stream), name);
}
void Engine::clear(const char* name) {
    int i = s->indices.at(name);
    check_cuda(cudaMemsetAsync(s->device[i], 0, s->sizes[i] * sizeof(float), s->stream), name);
}
void Engine::swap_buffers(const char* a, const char* b) {
    int i = s->indices.at(a), j = s->indices.at(b);
    if (s->sizes[i] != s->sizes[j]) throw std::runtime_error("Buffer size mismatch");
    std::swap(s->device[i], s->device[j]);
}
cudaStream_t Engine::stream() const { return s->stream; }
float* Engine::device_input(const char* name, size_t count) {
    return static_cast<float*>(s->device[s->index(name, true, count)]);
}
void Engine::enqueue() {
    check_cuda(cudaEventRecord(s->begin, s->stream), "start timing");
    if (!s->context->enqueueV2(s->device.data(), s->stream, nullptr))
        throw std::runtime_error("TensorRT enqueueV2 failed");
    check_cuda(cudaEventRecord(s->end, s->stream), "stop timing");
}
float Engine::finish() {
    check_cuda(cudaStreamSynchronize(s->stream), "stream sync");
    float ms;
    check_cuda(cudaEventElapsedTime(&ms, s->begin, s->end), "elapsed time");
    return ms;
}
}
