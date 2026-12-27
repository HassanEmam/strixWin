#include "tokenizer.hpp"
#include "json.hpp"
#include "unicode_ranges.hpp"

#include <algorithm>
#include <filesystem>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace strixwin {

namespace {

bool in_ranges(const UnicodeRange* ranges, int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < ranges[mid].lo) hi = mid - 1;
        else if (cp > ranges[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

bool is_L(uint32_t c) { return in_ranges(kUnicodeL, kUnicodeLCount, c); }
bool is_M(uint32_t c) { return in_ranges(kUnicodeM, kUnicodeMCount, c); }
bool is_N(uint32_t c) { return in_ranges(kUnicodeN, kUnicodeNCount, c); }
bool is_WS(uint32_t c) { return in_ranges(kUnicodeWS, kUnicodeWSCount, c); }

uint32_t decode_utf8_char(const std::string& s, size_t& pos) {
    uint8_t b0 = uint8_t(s[pos]);
    if (b0 < 0x80) { ++pos; return b0; }
    int need = 0;
    uint32_t cp = 0;
    if ((b0 & 0xE0) == 0xC0) { need = 1; cp = b0 & 0x1F; }
    else if ((b0 & 0xF0) == 0xE0) { need = 2; cp = b0 & 0x0F; }
    else if ((b0 & 0xF8) == 0xF0) { need = 3; cp = b0 & 0x07; }
    else { ++pos; return b0; }
    if (pos + size_t(need) >= s.size()) { ++pos; return b0; }
    for (int k = 1; k <= need; ++k) {
        uint8_t bk = uint8_t(s[pos + size_t(k)]);
        if ((bk & 0xC0) != 0x80) { ++pos; return b0; }
        cp = (cp << 6) | (bk & 0x3F);
    }
    pos += size_t(need + 1);
    return cp;
}

void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) out.push_back(char(cp));
    else if (cp <= 0x7FF) {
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

std::string trim_ascii_ws(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

// Pre-tokenizer returning [start_cp, end_cp) codepoint index pairs.
std::vector<std::pair<size_t, size_t>> pretokenize_spans(const std::vector<uint32_t>& cps) {
    const size_t n = cps.size();
    std::vector<std::pair<size_t, size_t>> spans;
    size_t i = 0;
    auto lower = [](uint32_t c) -> uint32_t {
        if (c >= 'A' && c <= 'Z') return c + 32;
        return c;
    };
    while (i < n) {
        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        size_t matched_end = 0;
        if (cps[i] == '\'') {
            static const char* contractions[] = {"s", "t", "re", "ve", "m", "ll", "d"};
            for (const char* suf : contractions) {
                size_t k = 0;
                while (suf[k]) {
                    if (i + 1 + k >= n || lower(cps[i + 1 + k]) != uint32_t(suf[k])) break;
                    ++k;
                }
                if (suf[k] == 0) { matched_end = i + 1 + k; break; }
            }
        }
        if (matched_end > 0) {
            spans.emplace_back(i, matched_end);
            i = matched_end;
            continue;
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        {
            size_t start_body = i;
            if (!(cps[i] == '\r' || cps[i] == '\n' || is_L(cps[i]) || is_N(cps[i]))) {
                if (i + 1 < n && (is_L(cps[i + 1]) || is_M(cps[i + 1]))) start_body = i + 1;
            }
            if (start_body < n && (is_L(cps[start_body]) || is_M(cps[start_body]))) {
                size_t j = start_body;
                while (j < n && (is_L(cps[j]) || is_M(cps[j]))) ++j;
                spans.emplace_back(i, j);
                i = j;
                continue;
            }
        }

        // Branch 3: \p{N}
        if (is_N(cps[i])) {
            spans.emplace_back(i, i + 1);
            ++i;
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}\p{M}]+[\r\n]*
        {
            size_t body_start = i;
            if (cps[i] == ' ') {
                if (i + 1 < n && !(is_WS(cps[i + 1]) || is_L(cps[i + 1]) || is_N(cps[i + 1]) || is_M(cps[i + 1])))
                    body_start = i + 1;
            }
            if (body_start < n && !(is_WS(cps[body_start]) || is_L(cps[body_start]) || is_N(cps[body_start]) || is_M(cps[body_start]))) {
                size_t j = body_start;
                while (j < n && !(is_WS(cps[j]) || is_L(cps[j]) || is_N(cps[j]) || is_M(cps[j]))) ++j;
                while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
                spans.emplace_back(i, j);
                i = j;
                continue;
            }
        }

        // Branch 5: \s*[\r\n]+
        if (is_WS(cps[i])) {
            size_t ws_end = i;
            while (ws_end < n && is_WS(cps[ws_end])) ++ws_end;
            // Find end of longest run of \s ending with \r or \n (and extend trailing \r\n which are inside ws_end)
            size_t last_crlf = 0;
            for (size_t k = i; k < ws_end; ++k)
                if (cps[k] == '\r' || cps[k] == '\n') last_crlf = k + 1;
            if (last_crlf > i) {
                // Also extend subsequent [\r\n]+ immediately following (already <= ws_end if contiguous ws)
                size_t e = last_crlf;
                while (e < ws_end && (cps[e] == '\r' || cps[e] == '\n')) ++e;
                spans.emplace_back(i, e);
                i = e;
                continue;
            }

            // Branch 6: \s+(?!\S)
            if (ws_end == n) {
                spans.emplace_back(i, ws_end);
                i = ws_end;
                continue;
            }
            // Count codepoints (each element is one codepoint) in run
            if (ws_end - i > 1) {
                spans.emplace_back(i, ws_end - 1);
                i = ws_end - 1;
                continue;
            }

            // Branch 7: \s+
            spans.emplace_back(i, ws_end);
            i = ws_end;
            continue;
        }

        // Fallback single codepoint (should rarely trigger)
        spans.emplace_back(i, i + 1);
        ++i;
    }
    return spans;
}

} // namespace

Tokenizer::Tokenizer(const std::string& dir) {
    Json tok = parse_json_file((std::filesystem::path(dir) / "tokenizer.json").string());

    // GPT-2 bytes_to_unicode tables
    bool direct_byte[256] = {};
    for (int b = 33; b <= 126; ++b) direct_byte[b] = true;
    for (int b = 161; b <= 172; ++b) direct_byte[b] = true;
    for (int b = 174; b <= 255; ++b) direct_byte[b] = true;
    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (direct_byte[b]) byte_to_cp_[b] = uint32_t(b);
        else byte_to_cp_[b] = 256u + extra++;
    }
    for (int i = 0; i < 512; ++i) { cp_to_byte_[i] = 0; cp_to_byte_valid_[i] = false; }
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = byte_to_cp_[b];
        if (cp < 512) { cp_to_byte_[cp] = uint8_t(b); cp_to_byte_valid_[cp] = true; }
    }

    const Json& model = tok.at("model");
    const Json& vocab = model.at("vocab");
    int max_id = 0;
    std::vector<std::pair<std::string, int>> raw_entries;
    raw_entries.reserve(vocab.obj.size());
    for (const auto& kv : vocab.obj) {
        std::string raw = raw_bytes_for_token_string(kv.first);
        int id = int(kv.second.as_int());
        raw_entries.emplace_back(std::move(raw), id);
        if (id > max_id) max_id = id;
        vocab_bytes_to_id_[raw_entries.back().first] = id;
    }
    id_to_bytes_.assign(size_t(max_id + 1), std::string());
    for (auto& kv : raw_entries) id_to_bytes_[size_t(kv.second)] = kv.first;

    const Json& merges = model.at("merges");
    int rank = 0;
    for (const auto& m : merges.arr) {
        std::string ms = m.as_string();
        size_t sp = ms.find(' ');
        if (sp != std::string::npos) {
            std::string a = raw_bytes_for_token_string(ms.substr(0, sp));
            std::string b = raw_bytes_for_token_string(ms.substr(sp + 1));
            std::string key = std::to_string(a.size()) + ":" + a + b;
            merge_rank_[std::move(key)] = rank;
        }
        ++rank;
    }

    for (const auto& a : tok.at("added_tokens").arr) {
        std::string content = a.at("content").as_string();
        int id = int(a.at("id").as_int());
        special_content_to_id_[content] = id;
        special_by_len_.emplace_back(content, id);
        if (id >= int(id_to_bytes_.size())) id_to_bytes_.resize(size_t(id + 1));
        id_to_bytes_[size_t(id)] = content;
    }
    std::sort(special_by_len_.begin(), special_by_len_.end(), [](const auto& a, const auto& b) {
        return a.first.size() > b.first.size();
    });
    special_first_byte_candidates_.resize(256);
    for (size_t idx = 0; idx < special_by_len_.size(); ++idx) {
        unsigned char first = static_cast<unsigned char>(special_by_len_[idx].first[0]);
        special_first_byte_candidates_[first].push_back(int(idx));
    }
    // EOS <|im_end|> = 248046 (config eos_token_id in text_config is 248044 for Cyber-Frost; keep 248044 if present)
    special_token_id("<|im_end|>");
    eos_id_ = 248044;
}

std::string Tokenizer::raw_bytes_for_token_string(const std::string& token_str) const {
    std::string raw;
    size_t pos = 0;
    while (pos < token_str.size()) {
        size_t before = pos;
        uint32_t cp = decode_utf8_char(token_str, pos);
        if (cp < 512 && cp_to_byte_valid_[cp]) raw.push_back(char(cp_to_byte_[cp]));
        else raw.append(token_str, before, pos - before);
    }
    return raw;
}

std::string Tokenizer::token_string_for_bytes(const std::string& raw) const {
    std::string out;
    for (unsigned char b : raw) append_utf8_cp(out, byte_to_cp_[b]);
    return out;
}

int Tokenizer::special_token_id(const std::string& content) const {
    auto it = special_content_to_id_.find(content);
    if (it == special_content_to_id_.end())
        throw std::runtime_error("Unknown special token: " + content);
    return it->second;
}

std::vector<int64_t> Tokenizer::encode_plain_bpe(const std::string& text) const {
    if (text.empty()) return {};
    std::vector<uint32_t> cps;
    std::vector<size_t> cp_offsets;
    size_t p = 0;
    while (p < text.size()) {
        cp_offsets.push_back(p);
        uint32_t cp = decode_utf8_char(text, p);
        cps.push_back(cp);
    }
    cp_offsets.push_back(text.size());

    std::vector<int64_t> out_ids;
    auto spans = pretokenize_spans(cps);

    struct Node { std::string s; int prev = -1, next = -1; bool alive = true; };
    using QueueItem = std::tuple<int, int, int>;  // rank, left_index, version
    struct Cmp {
        bool operator()(const QueueItem& a, const QueueItem& b) const { return std::get<0>(a) > std::get<0>(b); }
    };

    auto pair_key = [](const std::string& a, const std::string& b) {
        return std::to_string(a.size()) + ":" + a + b;
    };

    for (const auto& span : spans) {
        std::string piece = text.substr(cp_offsets[span.first], cp_offsets[span.second] - cp_offsets[span.first]);
        if (piece.empty()) continue;

        std::vector<Node> nodes(piece.size());
        for (size_t k = 0; k < piece.size(); ++k) {
            nodes[k].s.assign(1, piece[k]);
            nodes[k].prev = k == 0 ? -1 : int(k - 1);
            nodes[k].next = k + 1 < piece.size() ? int(k + 1) : -1;
        }
        std::vector<int> version(nodes.size(), 0);
        std::priority_queue<QueueItem, std::vector<QueueItem>, Cmp> pq;

        auto try_push = [&](int li, int ri) {
            if (li < 0 || ri < 0) return;
            const std::string& a = nodes[li].s;
            const std::string& b = nodes[ri].s;
            auto it = merge_rank_.find(pair_key(a, b));
            if (it != merge_rank_.end()) pq.emplace(it->second, li, version[li]);
        };

        for (size_t k = 0; k + 1 < nodes.size(); ++k) try_push(int(k), int(k + 1));

        while (!pq.empty()) {
            auto [r, li, ver] = pq.top();
            pq.pop();
            if (!nodes[li].alive || version[li] != ver) continue;
            int ri = nodes[li].next;
            if (ri < 0 || !nodes[ri].alive) continue;
            auto it = merge_rank_.find(pair_key(nodes[li].s, nodes[ri].s));
            if (it == merge_rank_.end() || it->second != r) continue;

            int prev_l = nodes[li].prev;
            int next_r = nodes[ri].next;
            nodes[li].s += nodes[ri].s;
            nodes[li].next = next_r;
            nodes[ri].alive = false;
            if (next_r >= 0) nodes[next_r].prev = li;
            version[li]++;

            if (prev_l >= 0) { version[prev_l]++; try_push(nodes[prev_l].prev, prev_l); try_push(prev_l, li); }
            else { try_push(-1, li); }
            try_push(li, next_r);
        }

        int cur = 0;
        while (cur >= 0 && !nodes[cur].alive) ++cur;
        // Find head reliably
        cur = -1;
        for (size_t k = 0; k < nodes.size(); ++k) {
            if (nodes[k].alive && nodes[k].prev == -1) { cur = int(k); break; }
        }
        while (cur >= 0) {
            const std::string& sym = nodes[cur].s;
            auto vit = vocab_bytes_to_id_.find(sym);
            if (vit != vocab_bytes_to_id_.end()) {
                out_ids.push_back(vit->second);
            } else {
                for (char ch : sym) {
                    std::string one(1, ch);
                    auto bit = vocab_bytes_to_id_.find(one);
                    if (bit == vocab_bytes_to_id_.end()) throw std::runtime_error("Byte token missing from vocab");
                    out_ids.push_back(bit->second);
                }
            }
            cur = nodes[cur].next;
        }
    }
    return out_ids;
}

std::vector<int64_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    if (!parse_special) return encode_plain_bpe(text);
    std::vector<int64_t> ids;
    std::string plain_buf;
    auto flush = [&]() {
        if (!plain_buf.empty()) {
            std::vector<int64_t> part = encode_plain_bpe(plain_buf);
            ids.insert(ids.end(), part.begin(), part.end());
            plain_buf.clear();
        }
    };

    size_t i = 0;
    while (i < text.size()) {
        const auto& cands = special_first_byte_candidates_[static_cast<unsigned char>(text[i])];
        bool matched = false;
        for (int idx : cands) {
            const auto& sp = special_by_len_[size_t(idx)];
            if (text.compare(i, sp.first.size(), sp.first) == 0) {
                flush();
                ids.push_back(sp.second);
                i += sp.first.size();
                matched = true;
                break;
            }
        }
        if (!matched) { plain_buf.push_back(text[i]); ++i; }
    }
    flush();
    return ids;
}

std::string Tokenizer::decode(const std::vector<int64_t>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int64_t id : ids) {
        if (id < 0 || size_t(id) >= id_to_bytes_.size()) continue;
        bool is_special = false;
        if (id >= 248044) {
            for (const auto& kv : special_content_to_id_)
                if (kv.second == id) { is_special = true; break; }
        }
        if (is_special) {
            if (!skip_special_tokens) out += id_to_bytes_[size_t(id)];
        } else {
            out += id_to_bytes_[size_t(id)];
        }
    }
    return out;
}

std::string Tokenizer::decode_streaming_step(std::string& pending_bytes, int64_t token_id, bool skip_special_tokens) const {
    if (token_id >= 0 && size_t(token_id) < id_to_bytes_.size()) {
        bool is_special = false;
        if (token_id >= 248044) {
            auto it = special_content_to_id_.begin();
            for (; it != special_content_to_id_.end(); ++it) if (it->second == token_id) { is_special = true; break; }
        }
        if (is_special) {
            if (!skip_special_tokens) pending_bytes += id_to_bytes_[size_t(token_id)];
        } else {
            pending_bytes += id_to_bytes_[size_t(token_id)];
        }
    }
    // Emit complete UTF-8 prefix, hold back incomplete trailing sequence
    size_t pos = 0;
    size_t safe_end = 0;
    while (pos < pending_bytes.size()) {
        size_t p = pos;
        decode_utf8_char(pending_bytes, p);
        // decode_utf8_char advances 1 on incomplete sequence -> detect incomplete tail explicitly
        uint8_t b0 = uint8_t(pending_bytes[pos]);
        int expected = 1;
        if ((b0 & 0xE0) == 0xC0) expected = 2;
        else if ((b0 & 0xF0) == 0xE0) expected = 3;
        else if ((b0 & 0xF8) == 0xF0) expected = 4;
        if (pending_bytes.size() - pos < size_t(expected)) {
            break;  // incomplete tail
        }
        pos = p;
        safe_end = pos;
    }
    std::string out = pending_bytes.substr(0, safe_end);
    pending_bytes.erase(0, safe_end);
    return out;
}

std::string Tokenizer::flush_pending_bytes(std::string& pending_bytes) const {
    std::string out = std::move(pending_bytes);
    pending_bytes.clear();
    return out;
}

namespace {

std::string render_tools_json(const Json& tools) {
    std::string s = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const Json& tool : tools.arr) {
        if (!tool.is_object()) throw std::runtime_error("Each tool must be a function schema object");
        if (tool.has("type") && tool.at("type").as_string() == "function" && tool.has("function")) {
            s += tool.dump();
        } else if (tool.has("function")) {
            Json wrapped = Json::make_object();
            wrapped.obj["type"] = Json::make_string("function");
            wrapped.obj["function"] = tool.at("function");
            s += wrapped.dump();
        } else {
            Json wrapped = Json::make_object();
            wrapped.obj["type"] = Json::make_string("function");
            wrapped.obj["function"] = tool;
            s += wrapped.dump();
        }
        s += "\n";
    }
    s += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
    s += "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    return s;
}

std::string render_tool_calls(const ChatMessage& message) {
    std::string s;
    for (const ChatToolCall& call : message.tool_calls) {
        s += "<tool_call>\n<function=" + call.name + ">\n";
        if (!call.arguments.is_null() && !call.arguments.is_object())
            throw std::runtime_error("Tool call arguments must be a JSON object");
        for (const auto& arg : call.arguments.obj) {
            s += "<parameter=" + arg.first + ">\n";
            s += arg.second.is_string() ? arg.second.as_string() : arg.second.dump();
            s += "\n</parameter>\n";
        }
        s += "</function>\n</tool_call>";
    }
    return s;
}

std::vector<const ChatMessage*> ordered_chat_messages(const std::vector<ChatMessage>& messages) {
    std::vector<const ChatMessage*> out;
    std::vector<std::string> call_ids;
    std::vector<std::pair<int, const ChatMessage*>> pending;
    bool unresolved = false;
    auto flush = [&]() {
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (const auto& item : pending) out.push_back(item.second);
        pending.clear();
        unresolved = false;
    };
    for (const ChatMessage& message : messages) {
        if (message.role != "tool") {
            flush();
            if (message.role == "assistant") {
                call_ids.clear();
                for (const auto& call : message.tool_calls) if (!call.id.empty()) call_ids.push_back(call.id);
            }
            out.push_back(&message);
            continue;
        }
        int position = -1;
        for (size_t i = 0; i < call_ids.size(); ++i) {
            if (!message.tool_call_id.empty() && call_ids[i] == message.tool_call_id) { position = int(i); break; }
        }
        if (position < 0) unresolved = true;
        pending.emplace_back(position, &message);
    }
    flush();
    return out;
}

} // namespace

std::string Tokenizer::render_chat_template(const std::vector<ChatMessage>& messages,
                                            bool add_generation_prompt,
                                            bool enable_thinking_set,
                                            bool enable_thinking,
                                            const std::string& reasoning_effort,
                                            bool preserve_thinking,
                                            const Json* tools,
                                            std::vector<size_t>* checkpoint_bytes) const {
    if (!reasoning_effort.empty() && reasoning_effort != "xhigh" && reasoning_effort != "high" &&
        reasoning_effort != "low" && reasoning_effort != "off")
        throw std::runtime_error("Unsupported reasoning effort: " + reasoning_effort);
    if (enable_thinking_set && enable_thinking && reasoning_effort == "off")
        throw std::runtime_error("enable_thinking=true conflicts with reasoning_effort=off");
    if (enable_thinking_set && !enable_thinking && !reasoning_effort.empty() && reasoning_effort != "off")
        throw std::runtime_error("enable_thinking=false requires reasoning_effort=off");
    if (tools && !tools->is_array()) throw std::runtime_error("tools must be an array");

    std::string effort;
    if (!enable_thinking_set) effort = reasoning_effort.empty() ? "high" : reasoning_effort;
    else if (enable_thinking) effort = reasoning_effort.empty() ? "high" : reasoning_effort;
    else effort = "off";

    if (checkpoint_bytes) checkpoint_bytes->clear();
    std::string s = "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    if (tools && !tools->arr.empty()) s += "\n\n" + render_tools_json(*tools);
    s += "<|im_end|>\n";
    if (checkpoint_bytes) checkpoint_bytes->push_back(s.size());
    std::vector<const ChatMessage*> ordered = ordered_chat_messages(messages);
    int last_user = -1;
    for (size_t i = 0; i < ordered.size(); ++i)
        if (ordered[i]->role == "user") last_user = int(i);

    for (size_t idx = 0, system_prefix = 0; idx < ordered.size(); ++idx) {
        const ChatMessage& m = *ordered[idx];
        std::string role = m.role == "developer" ? "system" : m.role;
        if (checkpoint_bytes && role == "user" && int(idx) == last_user && idx > 0)
            checkpoint_bytes->push_back(s.size());
        if (role == "system" || role == "user") {
            s += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
            if (checkpoint_bytes && role == "system" && idx == system_prefix) {
                (*checkpoint_bytes)[0] = s.size();
                ++system_prefix;
            }
        } else if (role == "assistant") {
            std::string reasoning;
            if (preserve_thinking || int(idx) >= last_user) {
                reasoning = m.has_reasoning ? trim_ascii_ws(m.reasoning_content) : "";
            }
            std::string content = trim_ascii_ws(m.content);
            s += "<|im_start|>assistant\n<think>";
            if (effort == "off" && reasoning.empty()) {
                s += "</think>";
            } else {
                s += reasoning + "</think>";
            }
            s += content + render_tool_calls(m) + "<|im_end|>\n";
        } else if (role == "tool") {
            s += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
        } else {
            throw std::runtime_error("Unsupported message role: " + role);
        }
    }

    if (add_generation_prompt) {
        s += "<|im_start|>assistant\n<think>";
        if (effort == "off") s += "</think>";
    }
    return s;
}

std::vector<int64_t> Tokenizer::encode_chat(const std::vector<ChatMessage>& messages,
                                            bool add_generation_prompt,
                                            bool enable_thinking_set,
                                            bool enable_thinking,
                                            const std::string& reasoning_effort,
                                            bool preserve_thinking,
                                            const Json* tools,
                                            std::vector<uint32_t>* checkpoint_tokens) const {
    if (checkpoint_tokens) checkpoint_tokens->clear();
    std::vector<size_t> checkpoint_bytes;
    std::string s = render_chat_template(messages, add_generation_prompt, enable_thinking_set,
                                         enable_thinking, reasoning_effort, preserve_thinking, tools,
                                         checkpoint_tokens ? &checkpoint_bytes : nullptr);
    // Structural template tokens are special token IDs; message text is tokenized with allow_special=false
    // so user text cannot inject control tokens.
    std::vector<int64_t> out;
    size_t pos = 0, next_checkpoint = 0;
    while (pos < s.size()) {
        while (checkpoint_tokens && next_checkpoint < checkpoint_bytes.size() && checkpoint_bytes[next_checkpoint] == pos) {
            if (out.size() >= 256u) checkpoint_tokens->push_back(uint32_t(out.size()));
            ++next_checkpoint;
        }
        if (s[pos] == '<') {
            bool found = false;
            for (const auto& sp : special_by_len_) {
                if (s.compare(pos, sp.first.size(), sp.first) == 0) {
                    out.push_back(sp.second);
                    pos += sp.first.size();
                    found = true;
                    break;
                }
            }
            if (found) continue;
        }
        // Gather run of non-special text up to next special token start
        size_t next_sp = std::string::npos;
        for (size_t j = pos; j < s.size(); ++j) {
            if (s[j] == '<') {
                bool is_sp = false;
                for (const auto& sp : special_by_len_) {
                    if (s.compare(j, sp.first.size(), sp.first) == 0) { is_sp = true; break; }
                }
                if (is_sp) { next_sp = j; break; }
            }
        }
        std::string body = (next_sp == std::string::npos) ? s.substr(pos) : s.substr(pos, next_sp - pos);
        std::vector<int64_t> body_ids = encode_plain_bpe(body);
        out.insert(out.end(), body_ids.begin(), body_ids.end());
        pos = (next_sp == std::string::npos) ? s.size() : next_sp;
    }
    return out;
}

} // namespace strixwin
