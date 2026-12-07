#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mini_infer/ops.hpp"
#include "mini_infer/safetensors.hpp"

namespace mini_infer {

struct Qwen2Config {
  int64_t hidden_size = 0;
  int64_t intermediate_size = 0;
  int64_t num_hidden_layers = 0;
  int64_t num_attention_heads = 0;
  int64_t num_key_value_heads = 0;
  int64_t max_position_embeddings = 0;
  int64_t vocab_size = 0;
  int64_t eos_token_id = 0;
  float rms_norm_epsilon = 0.0f;
  float rope_theta = 0.0f;

  static Qwen2Config load(const std::string& path);
};

struct GenerationResult {
  std::vector<int64_t> generated_tokens;
  std::vector<float> prefill_logits;
};

class Qwen2Model {
 public:
  Qwen2Model(const std::string& model_directory, int64_t max_sequence_length);

  const Qwen2Config& config() const { return config_; }

  void reset();
  std::vector<float> forward_token(int64_t token_id);
  GenerationResult generate(
      const std::vector<int64_t>& prompt_tokens,
      int64_t max_new_tokens);

 private:
  struct Layer {
    Bf16Vector input_norm;
    QuantizedWeight query_weight;
    Bf16Vector query_bias;
    QuantizedWeight key_weight;
    Bf16Vector key_bias;
    QuantizedWeight value_weight;
    Bf16Vector value_bias;
    QuantizedWeight output_weight;

    Bf16Vector post_attention_norm;
    QuantizedWeight gate_weight;
    QuantizedWeight up_weight;
    QuantizedWeight down_weight;

    std::vector<float> key_cache;
    std::vector<float> value_cache;
  };

  Qwen2Config config_;
  SafeTensors tensors_;
  QuantizedWeight token_embedding_;
  Bf16Vector final_norm_;
  std::vector<Layer> layers_;
  std::vector<float> inverse_frequencies_;
  int64_t head_dim_ = 0;
  int64_t key_value_width_ = 0;
  int64_t max_sequence_length_ = 0;
  int64_t sequence_length_ = 0;

  void initialize_layers();
};

}  // namespace mini_infer
