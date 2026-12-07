#include "mini_infer/safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

#include "mini_infer/json.hpp"

namespace mini_infer {
namespace {

std::string errno_message(const std::string& action) {
  return action + ": " + std::strerror(errno);
}

}  // namespace

SafeTensors::SafeTensors(const std::string& path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    throw std::runtime_error(errno_message("open " + path));
  }

  struct stat status {};
  if (::fstat(fd_, &status) != 0) {
    throw std::runtime_error(errno_message("fstat " + path));
  }
  file_size_ = static_cast<size_t>(status.st_size);
  if (file_size_ < 8) {
    throw std::runtime_error("safetensors file is too small: " + path);
  }

  mapped_ = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (mapped_ == MAP_FAILED) {
    mapped_ = nullptr;
    throw std::runtime_error(errno_message("mmap " + path));
  }

  uint64_t header_size = 0;
  std::memcpy(&header_size, mapped_, sizeof(header_size));
  if (header_size > file_size_ - 8) {
    throw std::runtime_error("invalid safetensors header size");
  }

  const auto* bytes = static_cast<const uint8_t*>(mapped_);
  const std::string_view header(
      reinterpret_cast<const char*>(bytes + 8),
      static_cast<size_t>(header_size));
  const Json root = Json::parse(header);
  const auto& objects = root.as_object();

  const size_t data_begin = 8 + static_cast<size_t>(header_size);
  const size_t data_size = file_size_ - data_begin;

  for (const auto& [name, description] : objects) {
    if (name == "__metadata__") {
      continue;
    }

    SafeTensorInfo info;
    info.dtype = description.at("dtype").as_string();
    for (const Json& dimension : description.at("shape").as_array()) {
      info.shape.push_back(dimension.as_int64());
    }

    const auto& offsets = description.at("data_offsets").as_array();
    if (offsets.size() != 2) {
      throw std::runtime_error("invalid data_offsets for tensor: " + name);
    }
    info.begin = static_cast<size_t>(offsets[0].as_int64());
    info.end = static_cast<size_t>(offsets[1].as_int64());
    if (info.begin > info.end || info.end > data_size) {
      throw std::runtime_error("tensor is outside file payload: " + name);
    }
    info.data = bytes + data_begin + info.begin;
    tensors_.emplace(name, std::move(info));
  }
}

SafeTensors::~SafeTensors() {
  if (mapped_ != nullptr) {
    ::munmap(mapped_, file_size_);
  }
  if (fd_ >= 0) {
    ::close(fd_);
  }
}

const SafeTensorInfo& SafeTensors::tensor(const std::string& name) const {
  const auto iterator = tensors_.find(name);
  if (iterator == tensors_.end()) {
    throw std::runtime_error("missing tensor: " + name);
  }
  return iterator->second;
}

Bf16Matrix SafeTensors::matrix(const std::string& name) const {
  const SafeTensorInfo& info = tensor(name);
  if (info.dtype != "BF16" || info.shape.size() != 2) {
    throw std::runtime_error("expected a rank-2 BF16 tensor: " + name);
  }
  return Bf16Matrix{
      reinterpret_cast<const uint16_t*>(info.data),
      info.shape[0],
      info.shape[1],
  };
}

Bf16Vector SafeTensors::vector(const std::string& name) const {
  const SafeTensorInfo& info = tensor(name);
  if (info.dtype != "BF16" || info.shape.size() != 1) {
    throw std::runtime_error("expected a rank-1 BF16 tensor: " + name);
  }
  return Bf16Vector{
      reinterpret_cast<const uint16_t*>(info.data),
      info.shape[0],
  };
}

}  // namespace mini_infer
