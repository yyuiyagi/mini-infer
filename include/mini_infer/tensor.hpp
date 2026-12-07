#pragma once

#include <bit>
#include <cstdint>
#include <utility>
#include <vector>

namespace mini_infer {

struct Bf16Matrix {
  const uint16_t* data = nullptr;
  int64_t rows = 0;
  int64_t cols = 0;
};

struct Bf16Vector {
  const uint16_t* data = nullptr;
  int64_t size = 0;
};

struct FloatMatrix {
  int64_t rows = 0;
  int64_t cols = 0;
  std::vector<float> data;

  FloatMatrix() = default;
  FloatMatrix(int64_t rows_value, int64_t cols_value)
      : rows(rows_value),
        cols(cols_value),
        data(static_cast<size_t>(rows_value * cols_value)) {}

  float* row(int64_t index) {
    return data.data() + index * cols;
  }
  const float* row(int64_t index) const {
    return data.data() + index * cols;
  }
};

inline float bf16_to_float(uint16_t bits) {
  const uint32_t expanded = static_cast<uint32_t>(bits) << 16;
  return std::bit_cast<float>(expanded);
}

}  // namespace mini_infer
