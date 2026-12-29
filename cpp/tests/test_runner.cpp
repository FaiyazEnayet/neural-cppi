#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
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
    test_fail_closed_validation();
    std::cout << "All C++ runner unit tests passed.\n";
    return 0;
}
