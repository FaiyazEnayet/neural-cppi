#ifndef NEURAL_CPPI_JSON_MINI_HPP
#define NEURAL_CPPI_JSON_MINI_HPP

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace neural_cppi::json {

class Value {
public:
    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value>;
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

    Value() : data_(nullptr) {}
    Value(std::nullptr_t) : data_(nullptr) {}
    Value(bool b) : data_(b) {}
    Value(double d) : data_(d) {}
    Value(std::string s) : data_(std::move(s)) {}
    Value(Array a) : data_(std::move(a)) {}
    Value(Object o) : data_(std::move(o)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
    bool is_bool() const { return std::holds_alternative<bool>(data_); }
    bool is_number() const { return std::holds_alternative<double>(data_); }
    bool is_string() const { return std::holds_alternative<std::string>(data_); }
    bool is_array() const { return std::holds_alternative<Array>(data_); }
    bool is_object() const { return std::holds_alternative<Object>(data_); }

    bool as_bool() const {
        if (!is_bool()) throw std::runtime_error("JSON value is not a boolean");
        return std::get<bool>(data_);
    }
    double as_double() const {
        if (!is_number()) throw std::runtime_error("JSON value is not a number");
        double v = std::get<double>(data_);
        if (!std::isfinite(v)) throw std::runtime_error("JSON number is not finite");
        return v;
    }
    int64_t as_int64() const {
        double v = as_double();
        return static_cast<int64_t>(std::llround(v));
    }
    const std::string& as_string() const {
        if (!is_string()) throw std::runtime_error("JSON value is not a string");
        return std::get<std::string>(data_);
    }
    const Array& as_array() const {
        if (!is_array()) throw std::runtime_error("JSON value is not an array");
        return std::get<Array>(data_);
    }
    const Object& as_object() const {
        if (!is_object()) throw std::runtime_error("JSON value is not an object");
        return std::get<Object>(data_);
    }

    bool contains(const std::string& key) const {
        if (!is_object()) return false;
        const auto& obj = std::get<Object>(data_);
        return obj.find(key) != obj.end();
    }

    const Value& at(const std::string& key) const {
        const auto& obj = as_object();
        auto it = obj.find(key);
        if (it == obj.end()) {
            throw std::runtime_error("Missing required JSON key: " + key);
        }
        return it->second;
    }

private:
    Storage data_;
};

class Parser {
public:
    explicit Parser(const std::string& src) : src_(src) {}

    Value parse() {
        skip_ws();
        Value v = parse_value(0);
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("Unexpected trailing character at offset " + std::to_string(pos_));
        }
        return v;
    }

private:
    static constexpr int kMaxDepth = 64;
    const std::string& src_;
    std::size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r' || src_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) {
            throw std::runtime_error("Unexpected end of JSON input");
        }
        return src_[pos_];
    }

    char get() {
        char c = peek();
        ++pos_;
        return c;
    }

    void expect(char expected) {
        char got = get();
        if (got != expected) {
            throw std::runtime_error(std::string("Expected '") + expected + "' at offset " +
                                     std::to_string(pos_ - 1));
        }
    }

    Value parse_value(int depth) {
        if (depth > kMaxDepth) {
            throw std::runtime_error("JSON nesting depth exceeded");
        }
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') return parse_string();
        if (c == 't') return parse_literal("true", Value(true));
        if (c == 'f') return parse_literal("false", Value(false));
        if (c == 'n') return parse_literal("null", Value(nullptr));
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        throw std::runtime_error(std::string("Unexpected token '") + c + "' at offset " +
                                 std::to_string(pos_));
    }

    Value parse_literal(const char* lit, Value result) {
        for (std::size_t i = 0; lit[i] != '\0'; ++i) {
            if (get() != lit[i]) {
                throw std::runtime_error(std::string("Invalid JSON literal expected ") + lit);
            }
        }
        return result;
    }

    Value parse_string() {
        expect('"');
        std::string out;
        while (pos_ < src_.size()) {
            char c = get();
            if (c == '"') return Value(std::move(out));
            if (c == '\\') {
                char esc = get();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default:
                        throw std::runtime_error("Unsupported JSON escape sequence");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    Value parse_number() {
        const char* start = src_.c_str() + pos_;
        char* end = nullptr;
        double val = std::strtod(start, &end);
        if (end == start) {
            throw std::runtime_error("Invalid JSON number at offset " + std::to_string(pos_));
        }
        if (!std::isfinite(val)) {
            throw std::runtime_error("Non-finite JSON number at offset " + std::to_string(pos_));
        }
        pos_ = static_cast<std::size_t>(end - src_.c_str());
        return Value(val);
    }

    Value parse_array(int depth) {
        expect('[');
        Value::Array arr;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return Value(std::move(arr));
        }
        while (true) {
            arr.push_back(parse_value(depth));
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') {
                throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
        }
        return Value(std::move(arr));
    }

    Value parse_object(int depth) {
        expect('{');
        Value::Object obj;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return Value(std::move(obj));
        }
        while (true) {
            skip_ws();
            std::string key = parse_string().as_string();
            skip_ws();
            expect(':');
            Value val = parse_value(depth);
            obj[std::move(key)] = std::move(val);
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') {
                throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
        }
        return Value(std::move(obj));
    }
};

inline Value parse(const std::string& text) {
    Parser parser(text);
    return parser.parse();
}

}  // namespace neural_cppi::json

#endif  // NEURAL_CPPI_JSON_MINI_HPP
