#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "json.hpp"

namespace strixwin {

struct ChatToolCall {
    std::string id;
    std::string name;
    Json arguments;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    bool has_reasoning = false;
    std::string tool_call_id;
    std::vector<ChatToolCall> tool_calls;
};

class Tokenizer {
public:
    // dir must contain tokenizer.json. The native Qwen4 chat template supports text messages and tools.
    explicit Tokenizer(const std::string& dir);

    std::vector<int64_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<int64_t>& ids, bool skip_special_tokens = true) const;
    // Decode incremental token ids while holding back incomplete UTF-8 tails; returns complete UTF-8 bytes.
    std::string decode_streaming_step(std::string& pending_bytes, int64_t token_id, bool skip_special_tokens = true) const;
    std::string flush_pending_bytes(std::string& pending_bytes) const;

    // Renders the Cyber-Frost / Qwen4 chat template to structured token segments.
    std::vector<int64_t> encode_chat(const std::vector<ChatMessage>& messages,
                                     bool add_generation_prompt = true,
                                     bool enable_thinking_set = false,
                                     bool enable_thinking = true,
                                     const std::string& reasoning_effort = "",
                                     bool preserve_thinking = true,
                                     const Json* tools = nullptr,
                                     std::vector<uint32_t>* checkpoint_tokens = nullptr) const;

    std::string render_chat_template(const std::vector<ChatMessage>& messages,
                                     bool add_generation_prompt = true,
                                     bool enable_thinking_set = false,
                                     bool enable_thinking = true,
                                     const std::string& reasoning_effort = "",
                                     bool preserve_thinking = true,
                                     const Json* tools = nullptr,
                                     std::vector<size_t>* checkpoint_bytes = nullptr) const;

    int special_token_id(const std::string& content) const;
    int eos_token_id() const { return eos_id_; }
    size_t vocab_size() const { return id_to_bytes_.size(); }

private:
    std::unordered_map<std::string, int> vocab_bytes_to_id_;
    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int> merge_rank_;
    std::unordered_map<std::string, int> special_content_to_id_;
    std::vector<std::pair<std::string, int>> special_by_len_;  // sorted longest first
    std::vector<int> byte_to_special_check_;                   // 256-byte first-byte lookup: -1 or index into special_by_len_ head? use vector of indices below
    std::vector<std::vector<int>> special_first_byte_candidates_;
    int eos_id_ = 248046;

    uint32_t byte_to_cp_[256];
    uint8_t cp_to_byte_[512];
    bool cp_to_byte_valid_[512];

    std::vector<int64_t> encode_plain_bpe(const std::string& text) const;
    std::string raw_bytes_for_token_string(const std::string& token_str) const;
    std::string token_string_for_bytes(const std::string& raw) const;
};

} // namespace strixwin
