#include "tool_parser.hpp"

#include <algorithm>

namespace strixwin {
namespace {

std::string trim(std::string value) {
    auto whitespace = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    size_t first = 0, last = value.size();
    while (first < last && whitespace(value[first])) ++first;
    while (last > first && whitespace(value[last - 1])) --last;
    return value.substr(first, last - first);
}

std::string parameter_value(std::string value) {
    if (!value.empty() && value.front() == '\n') value.erase(value.begin());
    if (!value.empty() && value.back() == '\n') value.pop_back();
    if (!value.empty() && value.back() == '\r') value.pop_back();
    return value;
}

bool parse_call_block(const std::string& block, ParsedToolCall& call) {
    const size_t function = block.find("<function=");
    if (function == std::string::npos) return false;
    const size_t name_end = block.find('>', function + 10);
    if (name_end == std::string::npos) return false;
    call.name = trim(block.substr(function + 10, name_end - function - 10));
    if (call.name.empty()) return false;
    call.arguments = Json::make_object();
    size_t cursor = name_end + 1;
    while (true) {
        const size_t parameter = block.find("<parameter=", cursor);
        if (parameter == std::string::npos) break;
        const size_t key_end = block.find('>', parameter + 11);
        if (key_end == std::string::npos) return false;
        const std::string key = trim(block.substr(parameter + 11, key_end - parameter - 11));
        const size_t value_end = block.find("</parameter>", key_end + 1);
        if (key.empty() || value_end == std::string::npos) return false;
        const std::string value = parameter_value(block.substr(key_end + 1, value_end - key_end - 1));
        try {
            call.arguments.obj[key] = parse_json(value);
        } catch (...) {
            call.arguments.obj[key] = Json::make_string(value);
        }
        cursor = value_end + 12;
    }
    return true;
}

} // namespace

ToolCallParseResult parse_qwen_tool_calls(const std::string& text) {
    ToolCallParseResult result;
    result.content = text;
    size_t cursor = 0;
    std::string content;
    while (true) {
        const size_t start = text.find("<tool_call>", cursor);
        if (start == std::string::npos) break;
        const size_t end = text.find("</tool_call>", start + 11);
        if (end == std::string::npos) {
            result.calls.clear();
            return result;
        }
        ParsedToolCall call;
        if (!parse_call_block(text.substr(start + 11, end - start - 11), call)) {
            result.calls.clear();
            return result;
        }
        content += text.substr(cursor, start - cursor);
        result.calls.push_back(std::move(call));
        cursor = end + 12;
    }
    if (result.calls.empty() && text.find("<function=") != std::string::npos) {
        cursor = 0;
        content.clear();
        while (true) {
            const size_t start = text.find("<function=", cursor);
            if (start == std::string::npos) break;
            const size_t end = text.find("</function>", start + 10);
            if (end == std::string::npos) {
                result.calls.clear();
                result.content = text;
                return result;
            }
            ParsedToolCall call;
            if (!parse_call_block(text.substr(start, end - start), call)) {
                result.calls.clear();
                result.content = text;
                return result;
            }
            content += text.substr(cursor, start - cursor);
            result.calls.push_back(std::move(call));
            cursor = end + 11;
        }
    }
    if (result.calls.empty()) return result;
    content += text.substr(cursor);
    result.content = trim(content);
    return result;
}

std::string tool_calls_json(const std::vector<ParsedToolCall>& calls, const std::string& response_id,
                            bool streaming) {
    Json output = Json::make_array();
    for (size_t i = 0; i < calls.size(); ++i) {
        Json call = Json::make_object();
        if (streaming) call.obj["index"] = Json::make_int(int64_t(i));
        call.obj["id"] = Json::make_string(response_id + "_call_" + std::to_string(i));
        call.obj["type"] = Json::make_string("function");
        Json function = Json::make_object();
        function.obj["name"] = Json::make_string(calls[i].name);
        function.obj["arguments"] = Json::make_string(calls[i].arguments.dump());
        call.obj["function"] = std::move(function);
        output.arr.push_back(std::move(call));
    }
    return output.dump();
}

} // namespace strixwin
