#pragma once
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

namespace edgevio {
void check_cuda(cudaError_t status, const char* operation);

struct Binding {
    const char* name;
    bool input;
    std::vector<int> shape;
};

// Owns one static-shape context, stream, events and linear float device buffers.
class Engine {
public:
    Engine(const std::string& path, const std::vector<Binding>& contract);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    void upload(const char* name, const float* host, size_t count);
    void download(const char* name, float* host, size_t count);
    void clear(const char* name);
    void swap_buffers(const char* a, const char* b);
    cudaStream_t stream() const;
    float* device_input(const char* name, size_t count);
    void enqueue();
    float finish();
private:
    struct State;
    std::unique_ptr<State> s;
};
}
