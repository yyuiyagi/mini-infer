#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "mini_infer/tensor.hpp"

namespace mini_infer {

struct SafeTensorInfo {
  std::string dtype;
  std::vector<int64_t> shape;
  size_t begin = 0;
  size_t end = 0;
  const uint8_t* data = nullptr;
};

class SafeTensors {
 public:
  explicit SafeTensors(const std::string& path);
  ~SafeTensors();

  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;
  SafeTensors(SafeTensors&&) = delete;
  SafeTensors& operator=(SafeTensors&&) = delete;

  const SafeTensorInfo& tensor(const std::string& name) const;
  Bf16Matrix matrix(const std::string& name) const;
  Bf16Vector vector(const std::string& name) const;

 private:
  int fd_ = -1;
  void* mapped_ = nullptr;
  size_t file_size_ = 0;
  std::map<std::string, SafeTensorInfo> tensors_;
};

}  // namespace mini_infer
