#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strixwin {

struct Json {
    enum class Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Json> arr;
    std::unordered_map<std::string, Json> obj;

    static Json make_null() { return Json(); }
    static Json make_bool(bool v) { Json j; j.type = Type::Bool; j.b = v; return j; }
    static Json make_int(int64_t v) { Json j; j.type = Type::Int; j.i = v; j.d = double(v); return j; }
    static Json make_double(double v) { Json j; j.type = Type::Double; j.d = v; j.i = int64_t(v); return j; }
    static Json make_string(std::string v) { Json j; j.type = Type::String; j.s = std::move(v); return j; }
    static Json make_array() { Json j; j.type = Type::Array; return j; }
    static Json make_object() { Json j; j.type = Type::Object; return j; }

    bool is_null() const { return type == Type::Null; }
    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_string() const { return type == Type::String; }
    bool has(const std::string& k) const { return is_object() && obj.find(k) != obj.end(); }

    const Json& at(const std::string& k) const;
    const Json& at(size_t idx) const;
    double as_double() const;
    int64_t as_int() const;
    int as_int(int def) const { return type == Type::Int ? int(i) : def; }
    bool as_bool(bool def = false) const { return type == Type::Bool ? b : def; }
    int value_or_int(const std::string& k, int def) const { return has(k) ? int(at(k).as_int()) : def; }
    double value_or_double(const std::string& k, double def) const { return has(k) ? at(k).as_double() : def; }
    std::string as_string() const;
    std::string string_or(const std::string& def) const { return is_string() ? s : def; }

    std::vector<int64_t> to_i64_vec() const;
    std::vector<int> to_int_vec() const;

    std::string dump() const;
    static std::string escape_string(const std::string& s);
};

Json parse_json(const std::string& text);
Json parse_json_file(const std::string& path);
std::string read_text_file(const std::string& path);

} // namespace strixwin
