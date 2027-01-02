#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "neural_cppi/policy_runner.hpp"

namespace {

bool approx_eq(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol;
}

void expect_true(bool cond, const std::string& label) {
    if (!cond) {
        std::cerr << "FAIL: " << label << "\n";
        std::exit(1);
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const std::string& label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "FAIL: expected exception for " << label << "\n";
        std::exit(1);
    }
}

void test_scaled_sigmoid_and_replay_reset() {
    const std::string manifest = R"JSON({
      "schema_version": 1,
      "policy_name": "CPPIPolicy",
      "policy_kind": "cppi_policy",
      "input_dim": 2,
      "output_dim": 1,
      "head": { "type": "scaled_sigmoid", "cap": 1.5 },
      "layers": [
        {
          "type": "linear",
          "in_features": 2,
          "out_features": 2,
          "activation": "tanh",
          "weight": [[1.0, 0.0], [0.0, 1.0]],
          "bias": [0.0, 0.0]
        },
        {
          "type": "linear",
          "in_features": 2,
          "out_features": 1,
          "activation": "identity",
          "weight": [[1.0, -1.0]],
          "bias": [0.0]
        }
      ]
    })JSON";

    auto runner = neural_cppi::PolicyRunner::from_manifest_json(manifest);
    neural_cppi::ReplayState state;
    std::vector<double> out;

    runner.step_replay(10, {0.0, 0.0}, out, state);
    expect_true(approx_eq(out[0], 0.75), "episode 10 step 1 output");
    expect_true(state.total_resets == 1, "episode 10 step 1 reset count");
    expect_true(state.steps_in_episode == 1, "episode 10 step 1 step count");

    runner.step_replay(10, {0.5, 0.5}, out, state);
    expect_true(approx_eq(out[0], 0.75), "episode 10 step 2 output");
    expect_true(state.total_resets == 1, "episode 10 step 2 reset count");
    expect_true(state.steps_in_episode == 2, "episode 10 step 2 step count");

    runner.step_replay(11, {0.0, 0.0}, out, state);
    expect_true(approx_eq(out[0], 0.75), "episode 11 step 1 output");
    expect_true(state.total_resets == 2, "episode 11 step 1 reset count");
    expect_true(state.steps_in_episode == 1, "episode 11 step 1 step count");
}

void test_residual_clipped_sigmoid() {
    const std::string manifest = R"JSON({
      "schema_version": 1,
      "policy_name": "BudgetFractionNet",
      "policy_kind": "budget_fraction_net",
      "input_dim": 1,
      "output_dim": 1,
      "head": { "type": "residual_clipped_sigmoid", "logit_clip": 2.0 },
      "layers": [
        {
          "type": "linear",
          "in_features": 1,
          "out_features": 1,
          "activation": "identity",
          "weight": [[10.0]],
          "bias": [0.0]
        }
      ]
    })JSON";

    auto runner = neural_cppi::PolicyRunner::from_manifest_json(manifest);
    auto out_high = runner.forward({1.0});
    auto out_low = runner.forward({-1.0});
    double expected_high = 1.0 - (1.0 / (1.0 + std::exp(-2.0)));
    double expected_low = 1.0 - (1.0 / (1.0 + std::exp(2.0)));
    expect_true(approx_eq(out_high[0], expected_high), "residual clipped high");
    expect_true(approx_eq(out_low[0], expected_low), "residual clipped low");
}

void test_softmax_numerical_stability() {
    const std::string manifest = R"JSON({
      "schema_version": 1,
      "policy_name": "MultiAssetPolicy",
      "policy_kind": "multi_asset_policy",
      "input_dim": 1,
      "output_dim": 3,
      "head": { "type": "softmax" },
      "layers": [
        {
          "type": "linear",
          "in_features": 1,
          "out_features": 3,
          "activation": "identity",
          "weight": [[1.0], [1.0], [1.0]],
          "bias": [1000.0, 1000.0, 1000.0]
        }
      ]
    })JSON";

    auto runner = neural_cppi::PolicyRunner::from_manifest_json(manifest);
    auto out = runner.forward({1.0});
    expect_true(approx_eq(out[0], 1.0 / 3.0), "softmax[0]");
    expect_true(approx_eq(out[1], 1.0 / 3.0), "softmax[1]");
    expect_true(approx_eq(out[2], 1.0 / 3.0), "softmax[2]");
}

void test_extreme_logit_bounds_and_simplex_invariants() {
    const std::string scaled_manifest = R"JSON({
      "schema_version": 1,
      "policy_name": "ScaledStress",
      "policy_kind": "cppi_policy",
      "input_dim": 1,
      "output_dim": 1,
      "head": { "type": "scaled_sigmoid", "cap": 2.5 },
      "layers": [
        {
          "type": "linear",
          "in_features": 1,
          "out_features": 1,
          "activation": "identity",
          "weight": [[1.0]],
          "bias": [0.0]
        }
      ]
    })JSON";
    const std::string softmax_manifest = R"JSON({
      "schema_version": 1,
      "policy_name": "SoftmaxStress",
      "policy_kind": "multi_asset_policy",
      "input_dim": 1,
      "output_dim": 4,
      "head": { "type": "softmax" },
      "layers": [
        {
          "type": "linear",
          "in_features": 1,
          "out_features": 4,
          "activation": "identity",
          "weight": [[1.0], [0.5], [-0.5], [-1.0]],
          "bias": [0.0, 0.25, -0.25, 0.0]
        }
      ]
    })JSON";

    auto scaled = neural_cppi::PolicyRunner::from_manifest_json(scaled_manifest);
    auto softmax = neural_cppi::PolicyRunner::from_manifest_json(softmax_manifest);
    const std::vector<double> probes = {-1e6, -1000.0, -25.0, 0.0, 25.0, 1000.0, 1e6};
    for (double x : probes) {
        auto y = scaled.forward({x});
        expect_true(std::isfinite(y[0]), "scaled_sigmoid finite under extreme logit");
        expect_true(y[0] >= 0.0 && y[0] <= 2.5, "scaled_sigmoid bounded in [0, cap]");

        auto p = softmax.forward({x});
        double sum = 0.0;
        for (double pi : p) {
            expect_true(std::isfinite(pi), "softmax entry finite under extreme logit");
            expect_true(pi >= 0.0 && pi <= 1.0, "softmax entry in [0, 1]");
            sum += pi;
        }
        expect_true(approx_eq(sum, 1.0, 1e-12), "softmax simplex sums to 1");
    }
}

void test_concurrent_workspace_determinism() {
    const std::string manifest = R"JSON({
      "schema_version": 1,
      "policy_name": "MultiAssetConcurrent",
      "policy_kind": "multi_asset_policy",
      "input_dim": 3,
      "output_dim": 3,
      "head": { "type": "softmax" },
      "layers": [
        {
          "type": "linear",
          "in_features": 3,
          "out_features": 4,
          "activation": "tanh",
          "weight": [
            [0.3, -0.7, 0.5],
            [-0.4, 0.2, 0.8],
            [0.9, 0.1, -0.6],
            [-0.2, 0.5, 0.4]
          ],
          "bias": [0.1, -0.2, 0.05, 0.3]
        },
        {
          "type": "linear",
          "in_features": 4,
          "out_features": 3,
          "activation": "identity",
          "weight": [
            [0.6, -0.3, 0.2, 0.4],
            [-0.5, 0.7, 0.1, -0.2],
            [0.2, 0.1, -0.8, 0.5]
          ],
          "bias": [0.0, 0.15, -0.1]
        }
      ]
    })JSON";

    const auto runner = neural_cppi::PolicyRunner::from_manifest_json(manifest);
    const std::size_t n_inputs = 256;
    std::vector<std::vector<double>> inputs;
    std::vector<std::vector<double>> expected;
    inputs.reserve(n_inputs);
    expected.reserve(n_inputs);
    for (std::size_t i = 0; i < n_inputs; ++i) {
        double x = static_cast<double>(i) * 0.03 - 3.5;
        std::vector<double> in = {std::sin(x), std::cos(x * 0.7), x * 0.25};
        expected.push_back(runner.forward(in));
        inputs.push_back(std::move(in));
    }

    const int n_threads = 4;
    std::vector<std::thread> threads;
    std::vector<bool> ok(n_threads, true);
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            auto ws = runner.make_workspace();
            std::vector<double> out(runner.output_dim, 0.0);
            for (int iter = 0; iter < 10; ++iter) {
                for (std::size_t i = 0; i < n_inputs; ++i) {
                    runner.forward_into(
                        inputs[i].data(),
                        inputs[i].size(),
                        out.data(),
                        out.size(),
                        ws);
                    for (std::size_t j = 0; j < runner.output_dim; ++j) {
                        if (out[j] != expected[i][j]) {
                            ok[t] = false;
                            return;
                        }
                    }
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    for (int t = 0; t < n_threads; ++t) {
        expect_true(ok[t], "concurrent workspace thread matches sequential output bit-for-bit");
    }
}

void test_fail_closed_validation() {
    const std::string manifest = R"JSON({
      "schema_version": 1,
      "policy_name": "CPPIPolicy",
      "policy_kind": "cppi_policy",
      "input_dim": 2,
      "output_dim": 1,
      "head": { "type": "scaled_sigmoid", "cap": 1.0 },
      "layers": [
        {
          "type": "linear",
          "in_features": 2,
          "out_features": 1,
          "activation": "identity",
          "weight": [[0.5, 0.5]],
          "bias": [0.0]
        }
      ]
    })JSON";

    auto runner = neural_cppi::PolicyRunner::from_manifest_json(manifest);
    auto ws = runner.make_workspace();
    double dummy_in[2] = {0.0, 0.0};
    double dummy_out[1] = {0.0};
    expect_throws([&]() { runner.forward_into(nullptr, 2, dummy_out, 1, ws); }, "null input pointer");
    expect_throws([&]() { runner.forward_into(dummy_in, 2, nullptr, 1, ws); }, "null output pointer");
    expect_throws([&]() { runner.forward({0.1}); }, "wrong input dim");
    expect_throws(
        [&]() { runner.forward({std::numeric_limits<double>::quiet_NaN(), 0.0}); },
        "NaN input");
    expect_throws(
        [&]() { runner.forward({std::numeric_limits<double>::infinity(), 0.0}); },
        "Inf input");
    expect_throws(
        []() { neural_cppi::PolicyRunner::from_manifest_json("{bad json"); },
        "malformed JSON");
    expect_throws(
        []() {
            neural_cppi::PolicyRunner::from_manifest_json(R"JSON({
              "schema_version": 99,
              "policy_name": "X",
              "policy_kind": "x",
              "input_dim": 1,
              "output_dim": 1,
              "head": { "type": "softmax" },
              "layers": []
            })JSON");
        },
        "unsupported schema_version");
}

}  // namespace

int main() {
    test_scaled_sigmoid_and_replay_reset();
    test_residual_clipped_sigmoid();
    test_softmax_numerical_stability();
    test_extreme_logit_bounds_and_simplex_invariants();
    test_concurrent_workspace_determinism();
    test_fail_closed_validation();
    std::cout << "All C++ runner unit tests passed.\n";
    return 0;
}
