CXX = g++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Werror -pedantic

BUILD_DIR = build
SRC_DIR = src

DATA_SKETCHES_INCLUDE = -I third_party/datasketches-cpp/filters/include -I third_party/datasketches-cpp/common/include

.PHONY: all clean python-check test experiments statistics consolidate plots run

all: $(BUILD_DIR)/test_filters \
     $(BUILD_DIR)/test_filters_synthetic \
     $(BUILD_DIR)/benchmark_datasketches \
     $(BUILD_DIR)/paired_benchmark \
     $(BUILD_DIR)/tuning_experiments \
     $(BUILD_DIR)/ablation_experiments

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_filters: $(SRC_DIR)/test_filters.cpp $(SRC_DIR)/filters.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/test_filters_synthetic: $(SRC_DIR)/test_filters_synthetic.cpp $(SRC_DIR)/filters.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/benchmark_datasketches: $(SRC_DIR)/benchmark_datasketches.cpp $(SRC_DIR)/filters.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DATA_SKETCHES_INCLUDE) $< -o $@

$(BUILD_DIR)/paired_benchmark: $(SRC_DIR)/paired_benchmark.cpp $(SRC_DIR)/filters.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/tuning_experiments: $(SRC_DIR)/tuning_experiments.cpp $(SRC_DIR)/filters.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/ablation_experiments: $(SRC_DIR)/ablation_experiments.cpp $(SRC_DIR)/filters.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

python-check:
	python -m py_compile scripts/plot_results.py scripts/paired_statistical_tests.py scripts/consolidate_results.py

test: all
	./$(BUILD_DIR)/test_filters
	./$(BUILD_DIR)/test_filters_synthetic

experiments: all
	./$(BUILD_DIR)/test_filters real 100000
	./$(BUILD_DIR)/benchmark_datasketches real 100000
	./$(BUILD_DIR)/benchmark_datasketches synthetic 1000000
	./$(BUILD_DIR)/paired_benchmark real 100000
	./$(BUILD_DIR)/paired_benchmark 100000
	./$(BUILD_DIR)/tuning_experiments real 100000
	./$(BUILD_DIR)/tuning_experiments synthetic 10000
	./$(BUILD_DIR)/ablation_experiments real 100000
	./$(BUILD_DIR)/ablation_experiments synthetic 10000

statistics:
	python scripts/paired_statistical_tests.py real 100000
	python scripts/paired_statistical_tests.py synthetic 100000

consolidate:
	python scripts/consolidate_results.py

plots:
	python scripts/plot_results.py

run: all
	$(MAKE) python-check
	$(MAKE) test
	$(MAKE) experiments
	$(MAKE) statistics
	$(MAKE) consolidate
	$(MAKE) plots

clean:
	rm -f $(BUILD_DIR)/test_filters \
	      $(BUILD_DIR)/test_filters_synthetic \
	      $(BUILD_DIR)/benchmark_datasketches \
	      $(BUILD_DIR)/paired_benchmark \
	      $(BUILD_DIR)/tuning_experiments \
	      $(BUILD_DIR)/ablation_experiments
