#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "neural_cppi/json_mini.hpp"
#include "neural_cppi/policy_runner.hpp"

namespace {

struct FixtureStep {
    int64_t step = 0;
    int64_t episode_id = 0;
    std::string label;
    std::vector<double> state;
};

struct LatencyStats {
    double min_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
};

std::string read_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::vector<FixtureStep> load_fixtures(const std::string& path, std::size_t expected_in_dim) {
    auto root = neural_cppi::json::parse(read_file(path));
    if (root.at("schema_version").as_int64() != 1) {
        throw std::runtime_error("Unsupported fixture schema_version");
    }
    std::vector<FixtureStep> steps;
    for (const auto& item : root.at("steps").as_array()) {
        FixtureStep fs;
        fs.step = item.at("step").as_int64();
        fs.episode_id = item.at("episode_id").as_int64();
        fs.label = item.at("label").as_string();
        for (const auto& v : item.at("state").as_array()) {
            fs.state.push_back(v.as_double());
        }
        if (fs.state.size() != expected_in_dim) {
            throw std::runtime_error("Fixture state dim mismatch at step " + std::to_string(fs.step));
        }
        steps.push_back(std::move(fs));
    }
    return steps;
}

double percentile(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    double pos = q * static_cast<double>(sorted.size() - 1);
    std::size_t idx = static_cast<std::size_t>(pos);
    return sorted[idx];
}

LatencyStats benchmark_single_step(
    const neural_cppi::PolicyRunner& runner,
    const std::vector<FixtureStep>& steps,
    std::size_t iters) {
    if (steps.empty() || iters == 0) {
        return {};
    }
    std::vector<double> out(runner.output_dim, 0.0);
    // Warmup passes to stabilize CPU caches and frequency.
    const std::size_t warmup = std::min<std::size_t>(1000, iters);
    for (std::size_t i = 0; i < warmup; ++i) {
        const auto& s = steps[i % steps.size()].state;
        runner.forward_into(s.data(), s.size(), out.data(), out.size());
    }

    std::vector<double> samples;
    samples.reserve(iters);
    volatile double sink = 0.0;
    for (std::size_t i = 0; i < iters; ++i) {
        const auto& s = steps[i % steps.size()].state;
        auto t0 = std::chrono::steady_clock::now();
        runner.forward_into(s.data(), s.size(), out.data(), out.size());
        auto t1 = std::chrono::steady_clock::now();
        sink = sink + out[0];
        std::chrono::duration<double, std::micro> elapsed = t1 - t0;
        samples.push_back(elapsed.count());
    }
    (void)sink;

    std::sort(samples.begin(), samples.end());
    return LatencyStats{
        samples.front(),
        percentile(samples, 0.50),
        percentile(samples, 0.95),
        percentile(samples, 0.99),
        samples.back(),
    };
}

void write_csv(
    const std::string& path,
    const std::vector<FixtureStep>& steps,
    const std::vector<std::vector<double>>& preds) {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("Failed to open output CSV: " + path);
    }
    ofs << std::setprecision(10);
    ofs << "step,episode_id,label";
    if (!preds.empty()) {
        for (std::size_t j = 0; j < preds[0].size(); ++j) {
            ofs << ",action_" << j;
        }
    }
    ofs << "\n";
    for (std::size_t i = 0; i < steps.size(); ++i) {
        ofs << steps[i].step << "," << steps[i].episode_id << "," << steps[i].label;
        for (double v : preds[i]) {
            ofs << "," << v;
        }
        ofs << "\n";
    }
}

void print_json_summary(
    const neural_cppi::PolicyRunner& runner,
    const std::vector<std::vector<double>>& preds,
    const neural_cppi::ReplayState& replay_state,
    const LatencyStats& stats,
    std::size_t bench_iters) {
    std::cout << std::setprecision(10);
    std::cout << "{\n";
    std::cout << "  \"policy_name\": \"" << runner.policy_name << "\",\n";
    std::cout << "  \"policy_kind\": \"" << runner.policy_kind << "\",\n";
    std::cout << "  \"episode_resets\": " << replay_state.total_resets << ",\n";
    std::cout << "  \"bench_iters\": " << bench_iters << ",\n";
    std::cout << "  \"latency_us\": {\n";
    std::cout << "    \"min\": " << stats.min_us << ",\n";
    std::cout << "    \"p50\": " << stats.p50_us << ",\n";
    std::cout << "    \"p95\": " << stats.p95_us << ",\n";
    std::cout << "    \"p99\": " << stats.p99_us << ",\n";
    std::cout << "    \"max\": " << stats.max_us << "\n";
    std::cout << "  },\n";
    std::cout << "  \"predictions\": [\n";
    for (std::size_t i = 0; i < preds.size(); ++i) {
        std::cout << "    [";
        for (std::size_t j = 0; j < preds[i].size(); ++j) {
            if (j > 0) std::cout << ", ";
            std::cout << preds[i][j];
        }
        std::cout << "]" << (i + 1 < preds.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string weights_path;
        std::string fixtures_path;
        std::string out_csv;
        std::size_t bench_iters = 0;
        bool json_summary = false;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--weights" && i + 1 < argc) {
                weights_path = argv[++i];
            } else if (arg == "--fixtures" && i + 1 < argc) {
                fixtures_path = argv[++i];
            } else if (arg == "--out" && i + 1 < argc) {
                out_csv = argv[++i];
            } else if (arg == "--bench" && i + 1 < argc) {
                bench_iters = static_cast<std::size_t>(std::stoull(argv[++i]));
            } else if (arg == "--json-summary") {
                json_summary = true;
            } else {
                std::cerr << "Unknown or incomplete argument: " << arg << "\n";
                return 2;
            }
        }

        if (weights_path.empty() || fixtures_path.empty()) {
            std::cerr << "Usage: neural_cppi_runner --weights <manifest.json> "
                         "--fixtures <fixtures.json> [--out <replay.csv>] "
                         "[--bench <iters>] [--json-summary]\n";
            return 2;
        }

        auto runner = neural_cppi::PolicyRunner::from_manifest_file(weights_path);
        auto steps = load_fixtures(fixtures_path, runner.input_dim);

        std::vector<std::vector<double>> preds;
        preds.reserve(steps.size());
        neural_cppi::ReplayState replay_state;
        for (const auto& step : steps) {
            std::vector<double> out(runner.output_dim, 0.0);
            runner.step_replay(step.episode_id, step.state, out, replay_state);
            preds.push_back(std::move(out));
        }

        if (!out_csv.empty()) {
            write_csv(out_csv, steps, preds);
        }

        LatencyStats stats = benchmark_single_step(runner, steps, bench_iters);
        if (json_summary) {
            print_json_summary(runner, preds, replay_state, stats, bench_iters);
        } else {
            std::cout << std::fixed << std::setprecision(4);
            std::cout << runner.policy_name << ": replayed " << steps.size()
                      << " steps across " << replay_state.total_resets << " episode(s)";
            if (bench_iters > 0) {
                std::cout << " | p50=" << stats.p50_us << " us, p95=" << stats.p95_us
                          << " us, p99=" << stats.p99_us << " us";
            }
            std::cout << "\n";
        }
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "Error: " << exc.what() << "\n";
        return 1;
    }
}
