#include "mini_infer/ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mini_infer {

QuantizedWeight gptq_quantize_noop(Bf16Matrix weight) {
  return QuantizedWeight{weight};
}

FloatMatrix linear_naive(
    const FloatMatrix& input,
    const QuantizedWeight& weight,
    const Bf16Vector* bias) {
  const Bf16Matrix matrix = weight.stored_bf16;
  if (input.cols != matrix.cols) {
    throw std::runtime_error("linear shape mismatch");
  }
  if (bias != nullptr && bias->size != matrix.rows) {
    throw std::runtime_error("linear bias shape mismatch");
  }

  FloatMatrix output(input.rows, matrix.rows);

#pragma omp parallel for collapse(2)
  for (int64_t row = 0; row < input.rows; ++row) {
    for (int64_t out_col = 0; out_col < matrix.rows; ++out_col) {
      const float* input_row = input.row(row);
      const uint16_t* weight_row =
          matrix.data + out_col * matrix.cols;

      float sum = bias == nullptr ? 0.0f : bf16_to_float(bias->data[out_col]);
      for (int64_t k = 0; k < matrix.cols; ++k) {
        sum += input_row[k] * bf16_to_float(weight_row[k]);
      }
      output.row(row)[out_col] = sum;
    }
  }
  return output;
}

FloatMatrix rms_norm(
    const FloatMatrix& input,
    const Bf16Vector& weight,
    float epsilon) {
  if (input.cols != weight.size) {
    throw std::runtime_error("rms_norm shape mismatch");
  }

  FloatMatrix output(input.rows, input.cols);
#pragma omp parallel for
  for (int64_t row = 0; row < input.rows; ++row) {
    const float* input_row = input.row(row);
    float* output_row = output.row(row);

    float sum_of_squares = 0.0f;
    for (int64_t column = 0; column < input.cols; ++column) {
      sum_of_squares += input_row[column] * input_row[column];
    }

    const float inverse_rms =
        1.0f / std::sqrt(sum_of_squares / static_cast<float>(input.cols) +
                         epsilon);
    for (int64_t column = 0; column < input.cols; ++column) {
      output_row[column] = input_row[column] * inverse_rms *
                           bf16_to_float(weight.data[column]);
    }
  }
  return output;
}

void apply_rope_inplace(
    FloatMatrix& tensor,
    int64_t position,
    int64_t heads,
    int64_t head_dim,
    const std::vector<float>& inverse_frequencies) {
  if (tensor.rows != 1 || tensor.cols != heads * head_dim) {
    throw std::runtime_error("RoPE expects [1, heads * head_dim]");
  }
  if (head_dim % 2 != 0 ||
      inverse_frequencies.size() != static_cast<size_t>(head_dim / 2)) {
    throw std::runtime_error("RoPE dimensions are invalid");
  }

  const int64_t half = head_dim / 2;
  float* values = tensor.data.data();

  for (int64_t head = 0; head < heads; ++head) {
    float* head_values = values + head * head_dim;
    for (int64_t i = 0; i < half; ++i) {
      const float angle =
          static_cast<float>(position) * inverse_frequencies[i];
      const float cosine = std::cos(angle);
      const float sine = std::sin(angle);

      const float first = head_values[i];
      const float second = head_values[i + half];
      head_values[i] = first * cosine - second * sine;
      head_values[i + half] = second * cosine + first * sine;
    }
  }
}

FloatMatrix attention_decode(
    const FloatMatrix& query,
    const std::vector<float>& key_cache,
    const std::vector<float>& value_cache,
    int64_t sequence_length,
    int64_t query_heads,
    int64_t key_value_heads,
    int64_t head_dim) {
  if (query.rows != 1 ||
      query.cols != query_heads * head_dim ||
      query_heads % key_value_heads != 0) {
    throw std::runtime_error("attention shapes are invalid");
  }
  if (sequence_length < 0 ||
      key_cache.size() <
          static_cast<size_t>(sequence_length * key_value_heads * head_dim) ||
      value_cache.size() <
          static_cast<size_t>(sequence_length * key_value_heads * head_dim)) {
    throw std::runtime_error("attention cache is too small");
  }
  if (sequence_length == 0) {
    throw std::runtime_error("attention needs at least one cached token");
  }

  const int64_t group_size = query_heads / key_value_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  FloatMatrix output(1, query_heads * head_dim);
  std::vector<float> scores(static_cast<size_t>(sequence_length));

  for (int64_t head = 0; head < query_heads; ++head) {
    const int64_t kv_head = head / group_size;
    const float* query_head = query.row(0) + head * head_dim;
    float* output_head = output.row(0) + head * head_dim;

    float maximum = -std::numeric_limits<float>::infinity();
    for (int64_t token = 0; token < sequence_length; ++token) {
      const float* key =
          key_cache.data() +
          (token * key_value_heads + kv_head) * head_dim;

      float dot = 0.0f;
      for (int64_t d = 0; d < head_dim; ++d) {
        dot += query_head[d] * key[d];
      }
      scores[static_cast<size_t>(token)] = dot * scale;
      maximum = std::max(maximum, scores[static_cast<size_t>(token)]);
    }

    float denominator = 0.0f;
    for (int64_t token = 0; token < sequence_length; ++token) {
      const float probability =
          std::exp(scores[static_cast<size_t>(token)] - maximum);
      scores[static_cast<size_t>(token)] = probability;
      denominator += probability;
    }

    std::fill(output_head, output_head + head_dim, 0.0f);
    for (int64_t token = 0; token < sequence_length; ++token) {
      const float probability =
          scores[static_cast<size_t>(token)] / denominator;
      const float* value =
          value_cache.data() +
          (token * key_value_heads + kv_head) * head_dim;
      for (int64_t d = 0; d < head_dim; ++d) {
        output_head[d] += probability * value[d];
      }
    }
  }
  return output;
}

FloatMatrix silu_multiply(
    const FloatMatrix& gate,
    const FloatMatrix& up) {
  if (gate.rows != up.rows || gate.cols != up.cols) {
    throw std::runtime_error("silu_multiply shape mismatch");
  }

  FloatMatrix output(gate.rows, gate.cols);
#pragma omp parallel for
  for (int64_t i = 0; i < gate.rows * gate.cols; ++i) {
    const float x = gate.data[static_cast<size_t>(i)];
    output.data[static_cast<size_t>(i)] =
        (x / (1.0f + std::exp(-x))) * up.data[static_cast<size_t>(i)];
  }
  return output;
}

void add_inplace(FloatMatrix& destination, const FloatMatrix& source) {
  if (destination.rows != source.rows ||
      destination.cols != source.cols) {
    throw std::runtime_error("add shape mismatch");
  }
  for (size_t i = 0; i < destination.data.size(); ++i) {
    destination.data[i] += source.data[i];
  }
}

int64_t argmax(const std::vector<float>& values) {
  if (values.empty()) {
    throw std::runtime_error("argmax of empty values");
  }
  return static_cast<int64_t>(
      std::max_element(values.begin(), values.end()) - values.begin());
}

}  // namespace mini_infer
