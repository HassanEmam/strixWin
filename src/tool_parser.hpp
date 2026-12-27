#pragma once

#include "json.hpp"

namespace strixwin {

struct ParsedToolCall {
    std::string name;
    Json arguments;
};

struct ToolCallParseResult {
    std::string content;
    std::vector<ParsedToolCall> calls;
};

ToolCallParseResult parse_qwen_tool_calls(const std::string& text);
std::string tool_calls_json(const std::vector<ParsedToolCall>& calls, const std::string& response_id,
                            bool streaming = false);

} // namespace strixwin
