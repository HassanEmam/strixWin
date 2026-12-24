#include "json.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace strixwin {

const Json& Json::at(const std::string& k) const {
    if (!is_object()) throw std::runtime_error("JSON value is not an object (key: " + k + ")");
    auto it = obj.find(k);
    if (it == obj.end()) throw std::runtime_error("Missing JSON key: " + k);
    return it->second;
}

const Json& Json::at(size_t idx) const {
    if (!is_array() || idx >= arr.size()) throw std::runtime_error("JSON array index out of range");
    return arr[idx];
}

double Json::as_double() const {
    if (type == Type::Double) return d;
    if (type == Type::Int) return double(i);
    if (type == Type::Bool) return b ? 1.0 : 0.0;
    if (type == Type::String) return std::stod(s);
    throw std::runtime_error("JSON value cannot convert to double");
}

int64_t Json::as_int() const {
    if (type == Type::Int) return i;
    if (type == Type::Double) return int64_t(d);
    if (type == Type::Bool) return b ? 1 : 0;
    if (type == Type::String) return std::stoll(s);
    throw std::runtime_error("JSON value cannot convert to int64");
}

std::string Json::as_string() const {
    if (type == Type::String) return s;
    throw std::runtime_error("JSON value is not a string");
}

std::vector<int64_t> Json::to_i64_vec() const {
    std::vector<int64_t> out;
    out.reserve(arr.size());
    for (const auto& v : arr) out.push_back(v.as_int());
    return out;
}

std::vector<int> Json::to_int_vec() const {
    std::vector<int> out;
    out.reserve(arr.size());
    for (const auto& v : arr) out.push_back(int(v.as_int()));
    return out;
}

namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(char(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(char(0xC0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(char(0xE0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(char(0xF0 | (cp >> 18)));
        out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    }
}

struct Parser {
    const char* p;
    const char* end;
    int depth = 0;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    char peek() {
        ws();
        if (p >= end) throw std::runtime_error("Unexpected end of JSON");
        return *p;
    }

    void expect(char c) {
        ws();
        if (p >= end || *p != c) throw std::runtime_error(std::string("Expected '") + c + "' in JSON");
        ++p;
    }

    uint32_t hex4() {
        if (end - p < 4) throw std::runtime_error("Incomplete \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else throw std::runtime_error("Invalid hex digit in \\u escape");
        }
        return v;
    }

    std::string str() {
        expect('"');
        std::string out;
        while (p < end) {
            char c = *p++;
            if (c == '"') return out;
            if (c == '\\') {
                if (p >= end) throw std::runtime_error("Incomplete escape");
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF)
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("Invalid escape in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    Json value() {
        if (++depth > 256) throw std::runtime_error("JSON nesting too deep");
        char c = peek();
        Json out;
        if (c == '{') {
            ++p;
            out = Json::make_object();
            if (peek() == '}') { ++p; --depth; return out; }
            while (true) {
                std::string k = str();
                expect(':');
                out.obj.emplace(std::move(k), value());
                char sep = peek();
                ++p;
                if (sep == '}') break;
                if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
        } else if (c == '[') {
            ++p;
            out = Json::make_array();
            if (peek() == ']') { ++p; --depth; return out; }
            while (true) {
                out.arr.push_back(value());
                char sep = peek();
                ++p;
                if (sep == ']') break;
                if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
        } else if (c == '"') {
            out = Json::make_string(str());
        } else if (c == 't' && end - p >= 4 && std::string(p, 4) == "true") {
            p += 4; out = Json::make_bool(true);
        } else if (c == 'f' && end - p >= 5 && std::string(p, 5) == "false") {
            p += 5; out = Json::make_bool(false);
        } else if (c == 'n' && end - p >= 4 && std::string(p, 4) == "null") {
            p += 4; out = Json();
        } else {
            const char* start = p;
            if (*p == '-') ++p;
            bool is_double = false;
            while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) {
                if (*p == '.' || *p == 'e' || *p == 'E') is_double = true;
                ++p;
            }
            if (p == start) throw std::runtime_error("Invalid JSON value");
            std::string num(start, size_t(p - start));
            if (is_double) out = Json::make_double(std::stod(num));
            else out = Json::make_int(std::stoll(num));
        }
        --depth;
        return out;
    }
};

} // namespace

Json parse_json(const std::string& text) {
    Parser parser{text.data(), text.data() + text.size()};
    Json v = parser.value();
    parser.ws();
    if (parser.p != parser.end) throw std::runtime_error("Trailing characters after JSON document");
    return v;
}

std::string read_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

Json parse_json_file(const std::string& path) {
    return parse_json(read_text_file(path));
}

std::string Json::escape_string(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

std::string Json::dump() const {
    switch (type) {
        case Type::Null: return "null";
        case Type::Bool: return b ? "true" : "false";
        case Type::Int: return std::to_string(i);
        case Type::Double: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", d);
            return buf;
        }
        case Type::String: return "\"" + escape_string(s) + "\"";
        case Type::Array: {
            std::string out = "[";
            for (size_t k = 0; k < arr.size(); ++k) {
                if (k) out += ",";
                out += arr[k].dump();
            }
            return out + "]";
        }
        case Type::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& kv : obj) {
                if (!first) out += ",";
                first = false;
                out += "\"" + escape_string(kv.first) + "\":" + kv.second.dump();
            }
            return out + "}";
        }
    }
    return "null";
}

} // namespace strixwin
