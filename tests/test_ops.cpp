#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini_infer/ops.hpp"

namespace {

constexpr float kTolerance = 1e-5f;

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void require_close(float actual, float expected, const std::string& message) {
  if (std::abs(actual - expected) > kTolerance) {
    throw std::runtime_error(
        message + ": expected " + std::to_string(expected) + ", got " +
        std::to_string(actual));
  }
}

uint16_t to_bf16(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t rounding_bias = 0x7FFF + ((bits >> 16) & 1U);
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

void test_noop_quantized_linear() {
  const std::vector<uint16_t> weight_bits{
      to_bf16(1.0f),
      to_bf16(2.0f),
      to_bf16(3.0f),
      to_bf16(4.0f),
  };
  const mini_infer::Bf16Matrix weight{
      weight_bits.data(),
      2,
      2,
  };

  mini_infer::FloatMatrix input(1, 2);
  input.data = {1.0f, 1.0f};

  const auto quantized = mini_infer::gptq_quantize_noop(weight);
  require(
      quantized.stored_bf16.data == weight_bits.data(),
      "no-op quantization must preserve the original weight");

  const mini_infer::FloatMatrix output =
      mini_infer::linear_naive(input, quantized);
  require_close(output.data[0], 3.0f, "linear output 0");
  require_close(output.data[1], 7.0f, "linear output 1");
}

void test_rms_norm() {
  const std::vector<uint16_t> weight_bits{
      to_bf16(1.0f),
      to_bf16(2.0f),
  };
  const mini_infer::Bf16Vector weight{weight_bits.data(), 2};

  mini_infer::FloatMatrix input(1, 2);
  input.data = {1.0f, 1.0f};

  const mini_infer::FloatMatrix output =
      mini_infer::rms_norm(input, weight, 0.0f);
  require_close(output.data[0], 1.0f, "rms_norm output 0");
  require_close(output.data[1], 2.0f, "rms_norm output 1");
}

void test_rope_origin_is_identity() {
  mini_infer::FloatMatrix values(1, 4);
  values.data = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> inverse_frequencies{1.0f, 0.5f};

  mini_infer::apply_rope_inplace(
      values, 0, 1, 4, inverse_frequencies);

  require_close(values.data[0], 1.0f, "RoPE output 0");
  require_close(values.data[1], 2.0f, "RoPE output 1");
  require_close(values.data[2], 3.0f, "RoPE output 2");
  require_close(values.data[3], 4.0f, "RoPE output 3");
}

void test_single_token_attention() {
  mini_infer::FloatMatrix query(1, 2);
  query.data = {1.0f, 2.0f};
  const std::vector<float> key_cache{3.0f, 4.0f};
  const std::vector<float> value_cache{5.0f, 6.0f};

  const mini_infer::FloatMatrix output =
      mini_infer::attention_decode(
          query, key_cache, value_cache, 1, 1, 1, 2);

  require_close(output.data[0], 5.0f, "attention output 0");
  require_close(output.data[1], 6.0f, "attention output 1");
}

void test_argmax() {
  require(
      mini_infer::argmax({1.0f, 4.0f, 2.0f}) == 1,
      "argmax returned the wrong index");
}

}  // namespace

int main() {
  try {
    test_noop_quantized_linear();
    test_rms_norm();
    test_rope_origin_is_identity();
    test_single_token_attention();
    test_argmax();
    std::cout << "all operator tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "operator test failed: " << error.what() << '\n';
    return 1;
  }
}
