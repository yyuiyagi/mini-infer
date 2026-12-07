#include "mini_infer/qwen2.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "mini_infer/json.hpp"

namespace mini_infer {
namespace {

Json load_json(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("failed to open JSON file: " + path);
  }
  std::ostringstream content;
  content << stream.rdbuf();
  return Json::parse(content.str());
}

std::string layer_tensor_name(
    int64_t layer,
    const std::string& suffix) {
  return "model.layers." + std::to_string(layer) + "." + suffix;
}

}  // namespace

Qwen2Config Qwen2Config::load(const std::string& path) {
  const Json root = load_json(path);

  Qwen2Config config;
  config.hidden_size = root.at("hidden_size").as_int64();
  config.intermediate_size = root.at("intermediate_size").as_int64();
  config.num_hidden_layers = root.at("num_hidden_layers").as_int64();
  config.num_attention_heads =
      root.at("num_attention_heads").as_int64();
  config.num_key_value_heads =
      root.at("num_key_value_heads").as_int64();
  config.max_position_embeddings =
      root.at("max_position_embeddings").as_int64();
  config.vocab_size = root.at("vocab_size").as_int64();
  config.eos_token_id = root.at("eos_token_id").as_int64();
  config.rms_norm_epsilon =
      static_cast<float>(root.at("rms_norm_eps").as_double());
  config.rope_theta =
      static_cast<float>(root.at("rope_theta").as_double());

  if (config.hidden_size % config.num_attention_heads != 0 ||
      config.num_attention_heads % config.num_key_value_heads != 0) {
    throw std::runtime_error("unsupported Qwen2 attention dimensions");
  }
  return config;
}

Qwen2Model::Qwen2Model(
    const std::string& model_directory,
    int64_t max_sequence_length)
    : config_(Qwen2Config::load(
          (std::filesystem::path(model_directory) / "config.json").string())),
      tensors_(
          (std::filesystem::path(model_directory) / "model.safetensors")
              .string()),
      token_embedding_(
          gptq_quantize_noop(
              tensors_.matrix("model.embed_tokens.weight"))),
      final_norm_(tensors_.vector("model.norm.weight")),
      max_sequence_length_(max_sequence_length) {
  if (max_sequence_length_ <= 0) {
    throw std::runtime_error("max_sequence_length must be positive");
  }

  head_dim_ = config_.hidden_size / config_.num_attention_heads;
  key_value_width_ = config_.num_key_value_heads * head_dim_;
  if (head_dim_ % 2 != 0) {
    throw std::runtime_error("RoPE requires an even head dimension");
  }

  inverse_frequencies_.resize(static_cast<size_t>(head_dim_ / 2));
  for (int64_t i = 0; i < head_dim_ / 2; ++i) {
    const double exponent =
        static_cast<double>(2 * i) / static_cast<double>(head_dim_);
    inverse_frequencies_[static_cast<size_t>(i)] =
        static_cast<float>(1.0 / std::pow(config_.rope_theta, exponent));
  }

  initialize_layers();
}

void Qwen2Model::initialize_layers() {
  const size_t cache_size = static_cast<size_t>(
      max_sequence_length_ * config_.num_key_value_heads * head_dim_);

  layers_.reserve(static_cast<size_t>(config_.num_hidden_layers));
  for (int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    Layer weights;
    weights.input_norm = tensors_.vector(
        layer_tensor_name(layer, "input_layernorm.weight"));

    weights.query_weight = gptq_quantize_noop(tensors_.matrix(
        layer_tensor_name(layer, "self_attn.q_proj.weight")));
    weights.query_bias = tensors_.vector(
        layer_tensor_name(layer, "self_attn.q_proj.bias"));
    weights.key_weight = gptq_quantize_noop(tensors_.matrix(
        layer_tensor_name(layer, "self_attn.k_proj.weight")));
    weights.key_bias = tensors_.vector(
        layer_tensor_name(layer, "self_attn.k_proj.bias"));
    weights.value_weight = gptq_quantize_noop(tensors_.matrix(
        layer_tensor_name(layer, "self_attn.v_proj.weight")));
    weights.value_bias = tensors_.vector(
        layer_tensor_name(layer, "self_attn.v_proj.bias"));
    weights.output_weight = gptq_quantize_noop(tensors_.matrix(
        layer_tensor_name(layer, "self_attn.o_proj.weight")));

    weights.post_attention_norm = tensors_.vector(
        layer_tensor_name(layer, "post_attention_layernorm.weight"));
    weights.gate_weight = gptq_quantize_noop(tensors_.matrix(
        layer_tensor_name(layer, "mlp.gate_proj.weight")));
    weights.up_weight = gptq_quantize_noop(tensors_.matrix(
        layer_tensor_name(layer, "mlp.up_proj.weight")));
    weights.down_weight = gptq_quantize_noop(tensors_.matrix(
        layer_tensor_name(layer, "mlp.down_proj.weight")));

    weights.key_cache.assign(cache_size, 0.0f);
    weights.value_cache.assign(cache_size, 0.0f);
    layers_.push_back(std::move(weights));
  }
}

void Qwen2Model::reset() {
  sequence_length_ = 0;
}

std::vector<float> Qwen2Model::forward_token(int64_t token_id) {
  if (token_id < 0 || token_id >= config_.vocab_size) {
    throw std::runtime_error("token id is outside the vocabulary");
  }
  if (sequence_length_ >= max_sequence_length_) {
    throw std::runtime_error("maximum sequence length reached");
  }

  FloatMatrix hidden(1, config_.hidden_size);
  const uint16_t* embedding_row =
      token_embedding_.stored_bf16.data + token_id * config_.hidden_size;
  for (int64_t i = 0; i < config_.hidden_size; ++i) {
    hidden.data[static_cast<size_t>(i)] =
        bf16_to_float(embedding_row[i]);
  }

  for (Layer& layer : layers_) {
    const FloatMatrix normalized =
        rms_norm(hidden, layer.input_norm, config_.rms_norm_epsilon);

    FloatMatrix query =
        linear_naive(normalized, layer.query_weight, &layer.query_bias);
    FloatMatrix key =
        linear_naive(normalized, layer.key_weight, &layer.key_bias);
    FloatMatrix value =
        linear_naive(normalized, layer.value_weight, &layer.value_bias);

    apply_rope_inplace(
        query,
        sequence_length_,
        config_.num_attention_heads,
        head_dim_,
        inverse_frequencies_);
    apply_rope_inplace(
        key,
        sequence_length_,
        config_.num_key_value_heads,
        head_dim_,
        inverse_frequencies_);

    float* key_destination =
        layer.key_cache.data() +
        sequence_length_ * config_.num_key_value_heads * head_dim_;
    float* value_destination =
        layer.value_cache.data() +
        sequence_length_ * config_.num_key_value_heads * head_dim_;
    std::copy(key.data.begin(), key.data.end(), key_destination);
    std::copy(value.data.begin(), value.data.end(), value_destination);

    const FloatMatrix attention = attention_decode(
        query,
        layer.key_cache,
        layer.value_cache,
        sequence_length_ + 1,
        config_.num_attention_heads,
        config_.num_key_value_heads,
        head_dim_);
    const FloatMatrix projected =
        linear_naive(attention, layer.output_weight);
    add_inplace(hidden, projected);

    const FloatMatrix post_norm = rms_norm(
        hidden, layer.post_attention_norm, config_.rms_norm_epsilon);
    const FloatMatrix gate =
        linear_naive(post_norm, layer.gate_weight);
    const FloatMatrix up =
        linear_naive(post_norm, layer.up_weight);
    const FloatMatrix activated = silu_multiply(gate, up);
    const FloatMatrix down =
        linear_naive(activated, layer.down_weight);
    add_inplace(hidden, down);
  }

  ++sequence_length_;

  const FloatMatrix normed =
      rms_norm(hidden, final_norm_, config_.rms_norm_epsilon);
  FloatMatrix logits =
      linear_naive(normed, token_embedding_);
  return std::move(logits.data);
}

GenerationResult Qwen2Model::generate(
    const std::vector<int64_t>& prompt_tokens,
    int64_t max_new_tokens) {
  if (prompt_tokens.empty()) {
    throw std::runtime_error("prompt token list is empty");
  }
  if (max_new_tokens < 0) {
    throw std::runtime_error("max_new_tokens must not be negative");
  }

  reset();
  GenerationResult result;

  std::vector<float> logits;
  for (int64_t token : prompt_tokens) {
    logits = forward_token(token);
  }
  result.prefill_logits = logits;

  for (int64_t generated = 0; generated < max_new_tokens; ++generated) {
    const int64_t next_token = argmax(logits);
    result.generated_tokens.push_back(next_token);
    if (next_token == config_.eos_token_id || next_token == 151643) {
      break;
    }
    if (generated + 1 < max_new_tokens) {
      logits = forward_token(next_token);
    }
  }

  return result;
}

}  // namespace mini_infer
