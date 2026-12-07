#include "mini_infer/json.hpp"

#include <charconv>
#include <stdexcept>
#include <string>
#include <utility>

namespace mini_infer {

class JsonParser {
 public:
  explicit JsonParser(std::string_view text) : text_(text) {}

  Json parse() {
    Json value = parse_value();
    skip_whitespace();
    if (position_ != text_.size()) {
      fail("unexpected trailing characters");
    }
    return value;
  }

 private:
  std::string_view text_;
  size_t position_ = 0;

  [[noreturn]] void fail(const std::string& message) const {
    throw std::runtime_error(
        "JSON parse error at byte " + std::to_string(position_) + ": " +
        message);
  }

  void skip_whitespace() {
    while (position_ < text_.size()) {
      const char c = text_[position_];
      if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
        break;
      }
      ++position_;
    }
  }

  bool consume(char expected) {
    skip_whitespace();
    if (position_ < text_.size() && text_[position_] == expected) {
      ++position_;
      return true;
    }
    return false;
  }

  void expect(char expected) {
    if (!consume(expected)) {
      fail(std::string("expected '") + expected + "'");
    }
  }

  void expect_literal(std::string_view literal) {
    if (text_.substr(position_, literal.size()) != literal) {
      fail("invalid literal");
    }
    position_ += literal.size();
  }

  Json parse_value() {
    skip_whitespace();
    if (position_ >= text_.size()) {
      fail("unexpected end of input");
    }

    switch (text_[position_]) {
      case '{':
        return parse_object();
      case '[':
        return parse_array();
      case '"': {
        Json value;
        value.type_ = Json::Type::kString;
        value.string_value_ = parse_string();
        return value;
      }
      case 't': {
        expect_literal("true");
        Json value;
        value.type_ = Json::Type::kBool;
        value.bool_value_ = true;
        return value;
      }
      case 'f': {
        expect_literal("false");
        Json value;
        value.type_ = Json::Type::kBool;
        value.bool_value_ = false;
        return value;
      }
      case 'n':
        expect_literal("null");
        return Json{};
      default:
        return parse_number();
    }
  }

  Json parse_object() {
    Json value;
    value.type_ = Json::Type::kObject;

    expect('{');
    if (consume('}')) {
      return value;
    }

    while (true) {
      skip_whitespace();
      if (position_ >= text_.size() || text_[position_] != '"') {
        fail("expected an object key");
      }
      std::string key = parse_string();
      expect(':');
      value.object_value_[std::move(key)] = parse_value();

      if (consume('}')) {
        break;
      }
      expect(',');
    }
    return value;
  }

  Json parse_array() {
    Json value;
    value.type_ = Json::Type::kArray;

    expect('[');
    if (consume(']')) {
      return value;
    }

    while (true) {
      value.array_value_.push_back(parse_value());
      if (consume(']')) {
        break;
      }
      expect(',');
    }
    return value;
  }

  static void append_utf8(std::string& output, uint32_t codepoint) {
    if (codepoint <= 0x7F) {
      output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7FF) {
      output.push_back(static_cast<char>(0xC0 | (codepoint >> 6)));
      output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else if (codepoint <= 0xFFFF) {
      output.push_back(static_cast<char>(0xE0 | (codepoint >> 12)));
      output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
      output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else {
      output.push_back(static_cast<char>(0xF0 | (codepoint >> 18)));
      output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F)));
      output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
      output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    }
  }

  uint32_t parse_hex_quad() {
    if (position_ + 4 > text_.size()) {
      fail("truncated unicode escape");
    }
    uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[position_++];
      value <<= 4;
      if (c >= '0' && c <= '9') {
        value |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        value |= static_cast<uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        value |= static_cast<uint32_t>(c - 'A' + 10);
      } else {
        fail("invalid unicode escape");
      }
    }
    return value;
  }

  std::string parse_string() {
    expect('"');
    std::string output;

    while (position_ < text_.size()) {
      const char c = text_[position_++];
      if (c == '"') {
        return output;
      }
      if (c != '\\') {
        output.push_back(c);
        continue;
      }

      if (position_ >= text_.size()) {
        fail("truncated escape");
      }
      const char escape = text_[position_++];
      switch (escape) {
        case '"':
        case '\\':
        case '/':
          output.push_back(escape);
          break;
        case 'b':
          output.push_back('\b');
          break;
        case 'f':
          output.push_back('\f');
          break;
        case 'n':
          output.push_back('\n');
          break;
        case 'r':
          output.push_back('\r');
          break;
        case 't':
          output.push_back('\t');
          break;
        case 'u': {
          uint32_t codepoint = parse_hex_quad();
          if (codepoint >= 0xD800 && codepoint <= 0xDBFF) {
            if (position_ + 2 > text_.size() ||
                text_[position_] != '\\' ||
                text_[position_ + 1] != 'u') {
              fail("unpaired high surrogate");
            }
            position_ += 2;
            const uint32_t low = parse_hex_quad();
            if (low < 0xDC00 || low > 0xDFFF) {
              fail("invalid low surrogate");
            }
            codepoint =
                0x10000 + ((codepoint - 0xD800) << 10) + (low - 0xDC00);
          }
          append_utf8(output, codepoint);
          break;
        }
        default:
          fail("unknown escape");
      }
    }

    fail("unterminated string");
  }

  Json parse_number() {
    skip_whitespace();
    const size_t start = position_;

    if (position_ < text_.size() && text_[position_] == '-') {
      ++position_;
    }
    while (position_ < text_.size() &&
           text_[position_] >= '0' && text_[position_] <= '9') {
      ++position_;
    }
    if (position_ < text_.size() && text_[position_] == '.') {
      ++position_;
      while (position_ < text_.size() &&
             text_[position_] >= '0' && text_[position_] <= '9') {
        ++position_;
      }
    }
    if (position_ < text_.size() &&
        (text_[position_] == 'e' || text_[position_] == 'E')) {
      ++position_;
      if (position_ < text_.size() &&
          (text_[position_] == '+' || text_[position_] == '-')) {
        ++position_;
      }
      while (position_ < text_.size() &&
             text_[position_] >= '0' && text_[position_] <= '9') {
        ++position_;
      }
    }

    if (position_ == start) {
      fail("expected a value");
    }

    double number = 0.0;
    const auto result = std::from_chars(
        text_.data() + start, text_.data() + position_, number);
    if (result.ec != std::errc{} || result.ptr != text_.data() + position_) {
      fail("invalid number");
    }

    Json value;
    value.type_ = Json::Type::kNumber;
    value.number_value_ = number;
    return value;
  }
};

Json Json::parse(std::string_view text) {
  return JsonParser(text).parse();
}

bool Json::as_bool() const {
  if (type_ != Type::kBool) {
    throw std::runtime_error("JSON value is not a bool");
  }
  return bool_value_;
}

double Json::as_double() const {
  if (type_ != Type::kNumber) {
    throw std::runtime_error("JSON value is not a number");
  }
  return number_value_;
}

int64_t Json::as_int64() const {
  const double value = as_double();
  const auto integer = static_cast<int64_t>(value);
  if (static_cast<double>(integer) != value) {
    throw std::runtime_error("JSON number is not an integer");
  }
  return integer;
}

const std::string& Json::as_string() const {
  if (type_ != Type::kString) {
    throw std::runtime_error("JSON value is not a string");
  }
  return string_value_;
}

const std::vector<Json>& Json::as_array() const {
  if (type_ != Type::kArray) {
    throw std::runtime_error("JSON value is not an array");
  }
  return array_value_;
}

const std::map<std::string, Json>& Json::as_object() const {
  if (type_ != Type::kObject) {
    throw std::runtime_error("JSON value is not an object");
  }
  return object_value_;
}

const Json& Json::at(std::string_view key) const {
  if (type_ != Type::kObject) {
    throw std::runtime_error("JSON value is not an object");
  }
  const auto iterator = object_value_.find(std::string(key));
  if (iterator == object_value_.end()) {
    throw std::runtime_error("missing JSON key: " + std::string(key));
  }
  return iterator->second;
}

bool Json::contains(std::string_view key) const {
  return type_ == Type::kObject &&
         object_value_.find(std::string(key)) != object_value_.end();
}

}  // namespace mini_infer
