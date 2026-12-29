CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic
INCLUDES := -Iinclude
BUILD_DIR ?= build

RUNNER_BIN := $(BUILD_DIR)/neural_cppi_runner
TEST_BIN := $(BUILD_DIR)/neural_cppi_cpp_tests

.PHONY: all test clean

all: $(RUNNER_BIN) $(TEST_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(RUNNER_BIN): src/main.cpp include/neural_cppi/json_mini.hpp include/neural_cppi/policy_runner.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@

$(TEST_BIN): tests/test_runner.cpp include/neural_cppi/json_mini.hpp include/neural_cppi/policy_runner.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
