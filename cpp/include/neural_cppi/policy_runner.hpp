#ifndef NEURAL_CPPI_POLICY_RUNNER_HPP
#define NEURAL_CPPI_POLICY_RUNNER_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "neural_cppi/json_mini.hpp"

namespace neural_cppi {

enum class Activation {
    Identity,
    Tanh,
};

enum class HeadType {
    ScaledSigmoid,
    ClippedSigmoid,
    ResidualClippedSigmoid,
    Softmax,
};

struct LinearLayer {
    std::size_t in_features = 0;
    std::size_t out_features = 0;
    Activation activation = Activation::Identity;
    // Row-major layout: weight[o * in_features + i]
    std::vector<double> weight;
    std::vector<double> bias;
};

struct HeadConfig {
    HeadType type = HeadType::ScaledSigmoid;
    double cap = 1.0;
    double logit_clip = 6.0;
};

struct ReplayState {
    bool initialized = false;
    int64_t current_episode_id = 0;
    std::size_t steps_in_episode = 0;
    std::size_t total_resets = 0;

    void reset(int64_t episode_id) {
        initialized = true;
        current_episode_id = episode_id;
        steps_in_episode = 0;
        ++total_resets;
    }
};

class PolicyRunner {
public:
    std::string policy_name;
    std::string policy_kind;
    std::size_t input_dim = 0;
    std::size_t output_dim = 0;
    HeadConfig head;
    std::vector<LinearLayer> layers;

    static PolicyRunner from_manifest_file(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) {
            throw std::runtime_error("Failed to open weights manifest: " + path);
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return from_manifest_json(oss.str());
    }

    static PolicyRunner from_manifest_json(const std::string& json_text) {
        auto root = json::parse(json_text);
        if (root.at("schema_version").as_int64() != 1) {
            throw std::runtime_error("Unsupported manifest schema_version");
        }
        PolicyRunner runner;
        runner.policy_name = root.at("policy_name").as_string();
        runner.policy_kind = root.at("policy_kind").as_string();
        auto in_d = root.at("input_dim").as_int64();
        auto out_d = root.at("output_dim").as_int64();
        if (in_d <= 0 || out_d <= 0) {
            throw std::runtime_error("Manifest input_dim and output_dim must be positive");
        }
        runner.input_dim = static_cast<std::size_t>(in_d);
        runner.output_dim = static_cast<std::size_t>(out_d);

        const auto& head_obj = root.at("head");
        std::string head_name = head_obj.at("type").as_string();
        if (head_name == "scaled_sigmoid") {
            runner.head.type = HeadType::ScaledSigmoid;
            runner.head.cap = head_obj.at("cap").as_double();
            if (runner.head.cap <= 0.0) {
                throw std::runtime_error("scaled_sigmoid cap must be positive");
            }
        } else if (head_name == "clipped_sigmoid") {
            runner.head.type = HeadType::ClippedSigmoid;
            runner.head.logit_clip = head_obj.at("logit_clip").as_double();
            if (runner.head.logit_clip <= 0.0) {
                throw std::runtime_error("clipped_sigmoid logit_clip must be positive");
            }
        } else if (head_name == "residual_clipped_sigmoid") {
            runner.head.type = HeadType::ResidualClippedSigmoid;
            runner.head.logit_clip = head_obj.at("logit_clip").as_double();
            if (runner.head.logit_clip <= 0.0) {
                throw std::runtime_error("residual_clipped_sigmoid logit_clip must be positive");
            }
        } else if (head_name == "softmax") {
            runner.head.type = HeadType::Softmax;
        } else {
            throw std::runtime_error("Unsupported head type: " + head_name);
        }

        const auto& layer_arr = root.at("layers").as_array();
        if (layer_arr.empty()) {
            throw std::runtime_error("Manifest layers array must not be empty");
        }
        std::size_t expected_in = runner.input_dim;
        std::size_t max_width = runner.input_dim;
        for (const auto& lv : layer_arr) {
            if (lv.at("type").as_string() != "linear") {
                throw std::runtime_error("Unsupported layer type: " + lv.at("type").as_string());
            }
            LinearLayer layer;
            auto lin_in = lv.at("in_features").as_int64();
            auto lin_out = lv.at("out_features").as_int64();
            if (lin_in <= 0 || lin_out <= 0) {
                throw std::runtime_error("Layer dimensions must be positive");
            }
            layer.in_features = static_cast<std::size_t>(lin_in);
            layer.out_features = static_cast<std::size_t>(lin_out);
            if (layer.in_features != expected_in) {
                throw std::runtime_error("Layer in_features mismatch against previous output");
            }
            std::string act = lv.at("activation").as_string();
            if (act == "identity") {
                layer.activation = Activation::Identity;
            } else if (act == "tanh") {
                layer.activation = Activation::Tanh;
            } else {
                throw std::runtime_error("Unsupported activation: " + act);
            }

            const auto& w_rows = lv.at("weight").as_array();
            if (w_rows.size() != layer.out_features) {
                throw std::runtime_error("Layer weight row count mismatch");
            }
            layer.weight.reserve(layer.out_features * layer.in_features);
            for (const auto& row_val : w_rows) {
                const auto& row = row_val.as_array();
                if (row.size() != layer.in_features) {
                    throw std::runtime_error("Layer weight column count mismatch");
                }
                for (const auto& cell : row) {
                    layer.weight.push_back(cell.as_double());
                }
            }

            const auto& b_arr = lv.at("bias").as_array();
            if (b_arr.size() != layer.out_features) {
                throw std::runtime_error("Layer bias length mismatch");
            }
            layer.bias.reserve(layer.out_features);
            for (const auto& cell : b_arr) {
                layer.bias.push_back(cell.as_double());
            }

            expected_in = layer.out_features;
            max_width = std::max(max_width, layer.out_features);
            runner.layers.push_back(std::move(layer));
        }

        if (expected_in != runner.output_dim) {
            throw std::runtime_error("Final layer out_features does not match manifest output_dim");
        }
        runner.scratch_a_.resize(max_width);
        runner.scratch_b_.resize(max_width);
        return runner;
    }

    // Allocation-free single-step forward pass writing into caller-provided output buffer.
    void forward_into(const double* input, std::size_t in_size, double* output, std::size_t out_size) const {
        if (in_size != input_dim) {
            throw std::invalid_argument("Input dimension mismatch in PolicyRunner::forward_into");
        }
        if (out_size != output_dim) {
            throw std::invalid_argument("Output dimension mismatch in PolicyRunner::forward_into");
        }
        for (std::size_t i = 0; i < input_dim; ++i) {
            if (!std::isfinite(input[i])) {
                throw std::invalid_argument("Non-finite input value encountered");
            }
            scratch_a_[i] = input[i];
        }

        double* src = scratch_a_.data();
        double* dst = scratch_b_.data();

        for (const auto& layer : layers) {
            const std::size_t n_in = layer.in_features;
            const std::size_t n_out = layer.out_features;
            const double* w = layer.weight.data();
            const double* b = layer.bias.data();
            for (std::size_t o = 0; o < n_out; ++o) {
                double acc = b[o];
                const double* row = w + o * n_in;
                for (std::size_t i = 0; i < n_in; ++i) {
                    acc += row[i] * src[i];
                }
                if (layer.activation == Activation::Tanh) {
                    acc = std::tanh(acc);
                }
                dst[o] = acc;
            }
            std::swap(src, dst);
        }

        apply_head(src, output);
    }

    std::vector<double> forward(const std::vector<double>& input) const {
        std::vector<double> output(output_dim, 0.0);
        forward_into(input.data(), input.size(), output.data(), output.size());
        return output;
    }

    void step_replay(
        int64_t episode_id,
        const std::vector<double>& input,
        std::vector<double>& output,
        ReplayState& state) const {
        if (!state.initialized || state.current_episode_id != episode_id) {
            state.reset(episode_id);
        }
        if (output.size() != output_dim) {
            output.resize(output_dim);
        }
        forward_into(input.data(), input.size(), output.data(), output.size());
        ++state.steps_in_episode;
    }

private:
    mutable std::vector<double> scratch_a_;
    mutable std::vector<double> scratch_b_;

    static double sigmoid(double x) {
        if (x >= 0.0) {
            double z = std::exp(-x);
            return 1.0 / (1.0 + z);
        }
        double z = std::exp(x);
        return z / (1.0 + z);
    }

    void apply_head(const double* logits, double* output) const {
        switch (head.type) {
            case HeadType::ScaledSigmoid:
                for (std::size_t i = 0; i < output_dim; ++i) {
                    output[i] = head.cap * sigmoid(logits[i]);
                }
                return;
            case HeadType::ClippedSigmoid:
                for (std::size_t i = 0; i < output_dim; ++i) {
                    double c = std::max(-head.logit_clip, std::min(head.logit_clip, logits[i]));
                    output[i] = sigmoid(c);
                }
                return;
            case HeadType::ResidualClippedSigmoid:
                for (std::size_t i = 0; i < output_dim; ++i) {
                    double c = std::max(-head.logit_clip, std::min(head.logit_clip, logits[i]));
                    output[i] = 1.0 - sigmoid(c);
                }
                return;
            case HeadType::Softmax: {
                double max_val = logits[0];
                for (std::size_t i = 1; i < output_dim; ++i) {
                    if (logits[i] > max_val) max_val = logits[i];
                }
                double sum = 0.0;
                for (std::size_t i = 0; i < output_dim; ++i) {
                    double e = std::exp(logits[i] - max_val);
                    output[i] = e;
                    sum += e;
                }
                double inv = 1.0 / sum;
                for (std::size_t i = 0; i < output_dim; ++i) {
                    output[i] *= inv;
                }
                return;
            }
        }
        throw std::runtime_error("Unknown head type");
    }
};

}  // namespace neural_cppi

#endif  // NEURAL_CPPI_POLICY_RUNNER_HPP
