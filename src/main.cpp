#include <omp.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini_infer/qwen2.hpp"

namespace {

struct Arguments {
  std::string model_directory = "models/Qwen2.5-0.5B-Instruct";
  std::string prompt_ids;
  std::string logits_output;
  int64_t max_new_tokens = 16;
  int64_t max_sequence_length = 2048;
  int threads = 8;
};

void print_usage(const char* program) {
  std::cerr
      << "Usage: " << program << " --prompt-ids ID,ID,... [options]\n"
      << "  --model DIR              model directory\n"
      << "  --prompt-ids IDS         comma-separated prompt token ids\n"
      << "  --max-new-tokens N       generated token limit (default: 16)\n"
      << "  --max-seq-len N          KV-cache capacity (default: 2048)\n"
      << "  --threads N              OpenMP threads (default: 8)\n"
      << "  --logits-out PATH        write prefill logits as raw float32\n";
}

int64_t parse_int64(const std::string& text, const std::string& name) {
  size_t consumed = 0;
  const long long value = std::stoll(text, &consumed);
  if (consumed != text.size()) {
    throw std::runtime_error("invalid integer for " + name + ": " + text);
  }
  return static_cast<int64_t>(value);
}

std::vector<int64_t> parse_token_ids(const std::string& text) {
  std::vector<int64_t> tokens;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (item.empty()) {
      throw std::runtime_error("empty token id in --prompt-ids");
    }
    tokens.push_back(parse_int64(item, "--prompt-ids"));
  }
  return tokens;
}

Arguments parse_arguments(int argc, char** argv) {
  Arguments arguments;

  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--help" || option == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    }
    if (index + 1 >= argc) {
      throw std::runtime_error("missing value for option " + option);
    }

    const std::string value = argv[++index];
    if (option == "--model") {
      arguments.model_directory = value;
    } else if (option == "--prompt-ids") {
      arguments.prompt_ids = value;
    } else if (option == "--max-new-tokens") {
      arguments.max_new_tokens =
          parse_int64(value, "--max-new-tokens");
    } else if (option == "--max-seq-len") {
      arguments.max_sequence_length =
          parse_int64(value, "--max-seq-len");
    } else if (option == "--threads") {
      arguments.threads =
          static_cast<int>(parse_int64(value, "--threads"));
    } else if (option == "--logits-out") {
      arguments.logits_output = value;
    } else {
      throw std::runtime_error("unknown option: " + option);
    }
  }

  if (arguments.prompt_ids.empty()) {
    throw std::runtime_error("--prompt-ids is required");
  }
  if (arguments.max_new_tokens < 0) {
    throw std::runtime_error("--max-new-tokens must not be negative");
  }
  if (arguments.threads <= 0) {
    throw std::runtime_error("--threads must be positive");
  }
  return arguments;
}

void write_logits(const std::string& path, const std::vector<float>& logits) {
  std::ofstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("failed to open logits output: " + path);
  }
  stream.write(
      reinterpret_cast<const char*>(logits.data()),
      static_cast<std::streamsize>(logits.size() * sizeof(float)));
  if (!stream) {
    throw std::runtime_error("failed to write logits output: " + path);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Arguments arguments = parse_arguments(argc, argv);
    const std::vector<int64_t> prompt_tokens =
        parse_token_ids(arguments.prompt_ids);

    const int64_t required_sequence =
        static_cast<int64_t>(prompt_tokens.size()) +
        arguments.max_new_tokens;
    if (required_sequence > arguments.max_sequence_length) {
      throw std::runtime_error(
          "prompt plus generated tokens exceed --max-seq-len");
    }

    omp_set_num_threads(arguments.threads);

    const auto load_started = std::chrono::steady_clock::now();
    mini_infer::Qwen2Model model(
        arguments.model_directory, arguments.max_sequence_length);
    const auto load_finished = std::chrono::steady_clock::now();

    const auto generation_started = std::chrono::steady_clock::now();
    const mini_infer::GenerationResult result =
        model.generate(prompt_tokens, arguments.max_new_tokens);
    const auto generation_finished = std::chrono::steady_clock::now();

    if (!arguments.logits_output.empty()) {
      write_logits(arguments.logits_output, result.prefill_logits);
    }

    const double load_seconds =
        std::chrono::duration<double>(load_finished - load_started).count();
    const double generation_seconds =
        std::chrono::duration<double>(
            generation_finished - generation_started)
            .count();

    std::cerr << "load_s=" << load_seconds
              << " generation_s=" << generation_seconds
              << " threads=" << arguments.threads << '\n';

    std::cout << "generated_ids=";
    for (size_t index = 0; index < result.generated_tokens.size(); ++index) {
      if (index != 0) {
        std::cout << ',';
      }
      std::cout << result.generated_tokens[index];
    }
    std::cout << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "mini_infer: " << error.what() << '\n';
    return 1;
  }
}
