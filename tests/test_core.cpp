#include "exl3.hpp"
#include "half.hpp"
#include "json.hpp"
#include "safetensors.hpp"
#include "sampling_distribution.hpp"
#include "tokenizer.hpp"
#include "tool_parser.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>

using namespace strixwin;

namespace {

void pack_tile_cpu(const uint16_t* syms256, int K, uint16_t* out_u16) {
    const int packed_size = 16 * K;
    std::vector<uint16_t> s_packed(packed_size, 0);
    for (int t = 0; t < 16; ++t) {
        int i = 16 * t;
        int j = K * t;
        int k = 32;
        uint32_t buf = 0;
        for (int n = 0; n < 16; ++n) {
            uint32_t v = uint32_t(syms256[i]) & uint32_t((1u << K) - 1u);
            k -= K;
            buf |= (v << k);
            if (k <= 16) {
                s_packed[j] = uint16_t((buf >> 16) & 0xffffu);
                buf = (buf << 16) & 0xffffffffu;
                k += 16;
                ++j;
            }
            ++i;
        }
    }
    for (int t = 0; t < packed_size / 2; ++t) {
        uint32_t u;
        std::memcpy(&u, &s_packed[2 * t], 4);
        uint32_t sw = ((u >> 16) | (u << 16));
        std::memcpy(out_u16 + 2 * t, &sw, 4);
    }
}

} // namespace

int main(int argc, char** argv) {
    int failures = 0;
    auto check = [&](bool cond, const std::string& what) {
        if (!cond) { std::cerr << "FAIL: " << what << "\n"; ++failures; }
        else std::cout << "PASS: " << what << "\n";
    };

    // 1. JSON + surrogate pairs
    {
        Json j = parse_json("{\"a\": [1, 2.5, true, null, \"\\u0041\\ud83d\\ude00\"], \"b\": {\"c\": \"x\"}}");
        check(j.at("a").at(4).as_string() == std::string("A\xF0\x9F\x98\x80"), "JSON unicode + surrogate pair");
        Json round = parse_json(j.dump());
        check(round.at("a").at(0).as_int() == 1 && round.at("b").at("c").as_string() == "x", "JSON dump roundtrip");
    }

    // 1b. Qwen function markup -> OpenAI tool calls
    {
        auto pure = parse_qwen_tool_calls("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>");
        check(pure.calls.size() == 1 && pure.content.empty(), "Tool parser extracts pure function call");
        check(pure.calls[0].name == "get_weather" && pure.calls[0].arguments.at("city").as_string() == "Paris" &&
              pure.calls[0].arguments.at("days").as_int() == 3, "Tool parser preserves names and typed arguments");
        auto bare = parse_qwen_tool_calls("\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n");
        check(bare.calls.size() == 1 && bare.content.empty() && bare.calls[0].name == "get_weather" &&
              bare.calls[0].arguments.at("city").as_string() == "Paris", "Tool parser accepts bare function markup");
        auto multiple = parse_qwen_tool_calls("Checking.\n<tool_call>\n<function=a>\n</function>\n</tool_call>\nThen\n<tool_call>\n<function=b>\n<parameter=options>\n{\"x\":true}\n</parameter>\n</function>\n</tool_call>");
        check(multiple.calls.size() == 2 && multiple.content == "Checking.\n\nThen", "Tool parser handles multiple calls and surrounding content");
        check(multiple.calls[1].arguments.at("options").at("x").as_bool(), "Tool parser decodes JSON object arguments");
        auto response = parse_json(tool_calls_json(multiple.calls, "resp", false));
        check(response.at(0).at("type").as_string() == "function" && response.at(0).at("id").as_string() == "resp_call_0" &&
              response.at(0).at("function").at("arguments").is_string(), "OpenAI tool_calls JSON schema");
        const std::string malformed = "prefix <tool_call> incomplete";
        auto bad = parse_qwen_tool_calls(malformed);
        check(bad.calls.empty() && bad.content == malformed, "Malformed tool markup remains ordinary content");
    }

    // 2. Half/BF16 roundtrip
    {
        bool ok = true;
        for (int i = 0; i < 65536; ++i) {
            uint16_t h = uint16_t(i);
            if ((h & 0x7C00u) == 0x7C00u) continue;  // skip inf/nan payloads
            uint16_t h2 = float_to_half(half_to_float(h));
            if (h2 != h) { ok = false; break; }
        }
        check(ok, "IEEE half bit-exact roundtrip over all finite values");
    }

    // 2b. Speculative rejection/residual sampling preserves the target distribution.
    {
        SamplingConfig cfg;
        cfg.top_k = 3;
        cfg.top_p = 1.0;
        auto target = make_sample_distribution({std::log(0.1f), std::log(0.2f), std::log(0.7f)}, cfg);
        auto draft = make_sample_distribution({std::log(0.6f), std::log(0.3f), std::log(0.1f)}, cfg);
        auto residual = residual_distribution(target, draft);
        check(std::abs(distribution_probability(residual, 2) - 1.0) < 1e-12,
              "Speculative residual keeps only positive target-minus-draft mass");
        std::mt19937_64 rng(1234567);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        std::array<uint64_t, 3> counts{};
        constexpr int trials = 300000;
        for (int i = 0; i < trials; ++i) {
            const int proposal = sample_from_distribution(draft, rng);
            const double p = distribution_probability(target, proposal);
            const double q = distribution_probability(draft, proposal);
            int sampled = proposal;
            if (uniform(rng) > std::min(1.0, p / q)) sampled = sample_from_distribution(residual, rng);
            ++counts[size_t(sampled)];
        }
        const std::array<double, 3> expected = {0.1, 0.2, 0.7};
        bool close = true;
        for (size_t i = 0; i < counts.size(); ++i)
            if (std::abs(double(counts[i]) / trials - expected[i]) > 0.003) close = false;
        check(close, "Speculative rejection sampling matches toy target distribution");
    }
    {
        std::vector<int> seen(256, 0);
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c) seen[exl3_elem_index(r, c)]++;
        bool bij = true;
        for (int s : seen) if (s != 1) bij = false;
        check(bij, "exl3_elem_index is a bijection on [0,255]");

        std::mt19937 rng(123);
        bool all_ok = true;
        for (int K = 1; K <= 8; ++K) {
            uint16_t syms[256];
            for (int i = 0; i < 256; ++i) syms[i] = uint16_t(rng() & ((1u << K) - 1u));
            uint16_t packed[256] = {};
            pack_tile_cpu(syms, K, packed);
            for (int e = 0; e < 256; ++e) {
                uint16_t w = exl3_extract_window(packed, K, e);
                if (int(w & ((1u << K) - 1u)) != int(syms[e])) all_ok = false;
            }
        }
        check(all_ok, "Trellis bit-packing roundtrip K=1..8");
    }

    // 4. EXL3 identity on synthetic matrix: y = had_out((had_in(x*suh)) @ W_code) * svh == x @ W_eff
    {
        Exl3Matrix m;
        m.in_features = 256; m.out_features = 256; m.bits = 4; m.cb = 1;
        m.trellis.resize(size_t(16) * 16 * 64);
        std::mt19937 rng(7);
        for (auto& v : m.trellis) v = uint16_t(rng());
        m.suh.resize(256); m.svh.resize(256);
        for (int i = 0; i < 256; ++i) { m.suh[i] = 0.5f + float(rng() % 1000) / 1000.0f; m.svh[i] = 0.5f + float(rng() % 1000) / 1000.0f; }
        std::vector<float> weff = exl3_dequantize_weight(m);
        {
            auto h2 = exl3_dequantize_weight_half2(m);
            double hmax = 0.0, se = 0.0, sr = 0.0;
            for (int n = 0; n < 256; ++n) for (int k = 0; k < 256; ++k) {
                uint32_t w = h2[size_t(n) * 128 + size_t(k / 2)];
                uint16_t hb = (k & 1) ? uint16_t(w >> 16) : uint16_t(w & 0xffffu);
                double d = double(half_to_float(hb)) - double(weff[size_t(n) * 256 + k]);
                hmax = std::max(hmax, std::abs(d)); se += d*d; sr += double(weff[size_t(n)*256+k]) * weff[size_t(n)*256+k];
            }
            double rl2 = std::sqrt(se / std::max(1e-12, sr));
            std::cout << "W_eff half2 vs reference max abs diff=" << hmax << " relL2=" << rl2 << "\n";
            check(rl2 < 1e-3, "exl3_dequantize_weight_half2 matches reference W_eff");
        }
        std::vector<float> wc = exl3_decode_wcode(m);
        std::vector<float> x(256, 0.0f), xh(256, 0.0f), yh(256, 0.0f), y(256, 0.0f);
        for (int i = 0; i < 256; ++i) x[i] = float(int(rng() % 2000) - 1000) / 1000.0f;
        for (int kb = 0; kb < 256; kb += 128) {
            float inb[128], outb[128];
            for (int i = 0; i < 128; ++i) inb[i] = x[kb + i] * m.suh[kb + i];
            hadamard128_vec(inb, outb);
            for (int i = 0; i < 128; ++i) xh[kb + i] = outb[i];
        }
        for (int n = 0; n < 256; ++n) {
            float s = 0.0f;
            for (int k = 0; k < 256; ++k) s += xh[k] * wc[size_t(k) * 256 + n];
            yh[n] = s;
        }
        for (int nb = 0; nb < 256; nb += 128) {
            float inb[128], outb[128];
            for (int i = 0; i < 128; ++i) inb[i] = yh[nb + i];
            hadamard128_vec(inb, outb);
            for (int i = 0; i < 128; ++i) y[nb + i] = outb[i] * m.svh[nb + i];
        }
        double max_rel = 0.0, max_abs = 0.0;
        for (int n = 0; n < 256; ++n) {
            double ref = 0.0;
            for (int k = 0; k < 256; ++k) ref += double(x[k]) * weff[size_t(n) * 256 + k];
            max_abs = std::max(max_abs, std::abs(ref - y[n]));
            max_rel = std::max(max_rel, std::abs(ref - y[n]) / std::max(1.0, std::abs(ref)));
        }
        std::cout << "EXL3 identity max_abs=" << max_abs << " max_rel=" << max_rel << "\n";
        check(max_rel < 1e-3, "EXL3 Hadamard + W_code runtime identity matches W_eff");
    }

    // 5. Tokenizer fixtures against HuggingFace tokenizers output
    std::string tok_dir = argc > 1 ? argv[1] : "C:/Users/hassa/inference/.cyber-frost-stage";
    try {
        Tokenizer tok(tok_dir);
        Json fixtures = parse_json_file("C:/Users/hassa/inference/strixWin/tests/fixtures/tokenizer_cases.json");
        int pass = 0, total = 0;
        for (const auto& c : fixtures.at("tokenize_cases").arr) {
            ++total;
            std::string text = c.at("text").as_string();
            std::vector<int64_t> got = tok.encode(text, true);
            std::vector<int64_t> want = c.at("ids").to_i64_vec();
            if (got == want) ++pass;
            else {
                std::cerr << "Tokenizer mismatch for: " << text.substr(0, 80) << "\n  want len " << want.size() << " got len " << got.size() << "\n";
            }
            std::string decoded = tok.decode(want, true);
            (void)decoded;
        }
        std::cout << "Tokenize exact-match: " << pass << "/" << total << "\n";
        check(pass == total, "All tokenizer pre-tokenizer/BPE fixtures exact");

        int cpass = 0, ctotal = 0;
        for (const auto& cc : fixtures.at("chat_cases").arr) {
            ++ctotal;
            std::vector<ChatMessage> msgs;
            for (const auto& m : cc.at("messages").arr) {
                ChatMessage cm;
                cm.role = m.at("role").as_string();
                cm.content = m.at("content").as_string();
                msgs.push_back(cm);
            }
            std::string rendered = cc.at("rendered").as_string();
            std::string got_render = tok.render_chat_template(
                msgs, true,
                cc.at("effort_kw").has("enable_thinking"),
                cc.at("effort_kw").has("enable_thinking") ? cc.at("effort_kw").at("enable_thinking").as_bool() : true);
            std::vector<int64_t> want_ids = cc.at("ids").to_i64_vec();
            std::vector<int64_t> got_ids = tok.encode(rendered, true);
            if (got_ids == want_ids) ++cpass;
            else std::cerr << "Chat tokenization mismatch for rendered len " << rendered.size() << " (got " << got_ids.size() << " ids vs " << want_ids.size() << ")\n";
            if (got_render != rendered) std::cerr << "Rendered string differs from Jinja fixture!\n";
        }
        std::cout << "Chat rendered encode exact-match: " << cpass << "/" << ctotal << "\n";
        check(cpass == ctotal, "All chat rendered tokenization fixtures exact");

        Json tools = parse_json("[{\"type\":\"function\",\"function\":{\"name\":\"add\",\"description\":\"Add integers\",\"parameters\":{\"type\":\"object\"}}}]");
        std::vector<ChatMessage> tool_msgs;
        tool_msgs.push_back({"user", "Use the tools.", "", false});
        ChatMessage assistant{"assistant", "", "", false};
        assistant.tool_calls.push_back({"call_a", "add", parse_json("{\"a\":1,\"b\":2}")});
        assistant.tool_calls.push_back({"call_b", "add", parse_json("{\"a\":3,\"b\":4}")});
        tool_msgs.push_back(assistant);
        tool_msgs.push_back({"tool", "second", "", false, "call_b"});
        tool_msgs.push_back({"tool", "first", "", false, "call_a"});
        tool_msgs.push_back({"user", "Continue", "", false});
        std::string tool_render = tok.render_chat_template(tool_msgs, true, true, false, "", true, &tools);
        check(tool_render.find("# Tools") != std::string::npos && tool_render.find("<function=add>") != std::string::npos &&
              tool_render.find("<parameter=a>") != std::string::npos, "Chat template renders tools and calls");
        size_t first_tool = tool_render.find("<|im_start|>tool\nfirst");
        size_t second_tool = tool_render.find("<|im_start|>tool\nsecond");
        check(first_tool != std::string::npos && second_tool != std::string::npos && first_tool < second_tool,
              "Chat template orders resolved tool results");
        bool thinking_conflict = false;
        try { (void)tok.render_chat_template(tool_msgs, true, true, true, "off"); }
        catch (const std::exception&) { thinking_conflict = true; }
        check(thinking_conflict, "Chat template rejects conflicting thinking options");

        std::string long_system;
        for (int i = 0; i < 80; ++i) long_system += "Stable agent instruction " + std::to_string(i) + ": preserve tools and conversation state. ";
        std::vector<ChatMessage> checkpoint_msgs = {
            {"system", long_system, "", false},
            {"user", "First question", "", false},
            {"assistant", "First answer", "", false},
            {"user", "Changed final question", "", false},
        };
        std::vector<uint32_t> checkpoints;
        auto checkpoint_ids = tok.encode_chat(checkpoint_msgs, true, true, false, "", true, nullptr, &checkpoints);
        auto plain_ids = tok.encode_chat(checkpoint_msgs, true, true, false);
        check(checkpoint_ids == plain_ids && checkpoints.size() == 2 && checkpoints[0] < checkpoints[1] && checkpoints[1] < plain_ids.size(),
              "Chat semantic checkpoints preserve tokenization");
        auto system_ids = tok.encode_chat({checkpoint_msgs[0]}, false, true, false);
        std::vector<ChatMessage> history_msgs(checkpoint_msgs.begin(), checkpoint_msgs.end() - 1);
        auto history_ids = tok.encode_chat(history_msgs, false, true, false);
        check(std::equal(system_ids.begin(), system_ids.end(), checkpoint_ids.begin()) && system_ids.size() == checkpoints[0] &&
              std::equal(history_ids.begin(), history_ids.end(), checkpoint_ids.begin()) && history_ids.size() == checkpoints[1],
              "Chat semantic checkpoints identify exact token prefixes");
    } catch (const std::exception& e) {
        std::cerr << "Tokenizer test exception: " << e.what() << "\n";
        ++failures;
    }

    if (failures == 0) std::cout << "ALL CORE TESTS PASSED\n";
    return failures == 0 ? 0 : 1;
}
