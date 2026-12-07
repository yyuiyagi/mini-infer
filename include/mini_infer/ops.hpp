#pragma once

#include <cstdint>
#include <vector>

#include "mini_infer/tensor.hpp"

namespace mini_infer {

// This is the stable boundary for the future GPTQ weight format. For now it
// keeps the original BF16 matrix and does not consume memory or change values.
struct QuantizedWeight {
  Bf16Matrix stored_bf16;
};

QuantizedWeight gptq_quantize_noop(Bf16Matrix weight);

FloatMatrix linear_naive(
    const FloatMatrix& input,
    const QuantizedWeight& weight,
    const Bf16Vector* bias = nullptr);

FloatMatrix rms_norm(
    const FloatMatrix& input,
    const Bf16Vector& weight,
    float epsilon);

void apply_rope_inplace(
    FloatMatrix& tensor,
    int64_t position,
    int64_t heads,
    int64_t head_dim,
    const std::vector<float>& inverse_frequencies);

FloatMatrix attention_decode(
    const FloatMatrix& query,
    const std::vector<float>& key_cache,
    const std::vector<float>& value_cache,
    int64_t sequence_length,
    int64_t query_heads,
    int64_t key_value_heads,
    int64_t head_dim);

FloatMatrix silu_multiply(
    const FloatMatrix& gate,
    const FloatMatrix& up);

void add_inplace(FloatMatrix& destination, const FloatMatrix& source);

int64_t argmax(const std::vector<float>& values);

}  // namespace mini_infer
