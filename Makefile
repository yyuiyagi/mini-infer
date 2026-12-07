CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic
CPPFLAGS ?= -Iinclude
LDFLAGS ?=
LDLIBS ?= -fopenmp

BUILD_DIR := build
TARGET := $(BUILD_DIR)/mini_infer
TEST_TARGET := $(BUILD_DIR)/test_ops
SOURCES := src/main.cpp src/json.cpp src/safetensors.cpp src/ops.cpp src/qwen2.cpp
OBJECTS := $(SOURCES:src/%.cpp=$(BUILD_DIR)/%.o)
HEADERS := $(shell find include -type f -name '*.hpp')

.PHONY: all clean run test

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD_DIR)/%.o: src/%.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp -c $< -o $@

$(TEST_TARGET): tests/test_ops.cpp src/ops.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp \
		tests/test_ops.cpp src/ops.cpp -o $@ $(LDFLAGS) $(LDLIBS)

test: $(TEST_TARGET)
	./$(TEST_TARGET)

run: $(TARGET)
	.venv/bin/python scripts/run_cpp.py --prompt "你好，介绍一下你自己。"

clean:
	rm -rf $(BUILD_DIR)
