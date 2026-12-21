#pragma once
#include "edgevio/engine.hpp"
#include <array>
#include <cmath>
#include <stdexcept>

namespace edgevio {
using Features = std::array<float, 5 * 1152>;
using Logits = std::array<float, 5>;

inline double scene_score(const Logits& logits) {
    double sum = 0;
    for (double x : logits) {
        if (!std::isfinite(x)) throw std::runtime_error("Nonfinite logit");
        sum += 1.0 / (1.0 + std::exp(-x));
    }
    return sum / logits.size();
}

class HlcDetector {
    Engine engine;
public:
    explicit HlcDetector(const std::string& path)
        : engine(path, {{"features", true, {5,1152}}, {"history", true, {5,32,4}},
                        {"logits", false, {5}}, {"updated_history", false, {5,32,4}}}) {
        reset();
    }
    void reset() {
        engine.clear("history");
        engine.clear("updated_history");
    }
    Logits step(const Features& features, float& milliseconds) {
        Logits logits{};
        engine.upload("features", features.data(), features.size());
        engine.enqueue();
        engine.download("logits", logits.data(), logits.size());
        milliseconds = engine.finish();
        engine.swap_buffers("history", "updated_history");
        return logits;
    }
};
}
