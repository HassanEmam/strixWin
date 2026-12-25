#include "http_server.hpp"
#include "json.hpp"
#include "model.hpp"
#include "sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace strixwin;

struct Args {
    std::string mode = "serve";
    std::string model_dir;
    std::string tokenizer_dir;
    std::string pack_cache;
    std::string host = "127.0.0.1";
    int port = 8000;
    int max_ctx = 16384;
    int chunk_size = 4096;
    int max_new_tokens = 512;
    int num_draft_tokens = 0;
    double temperature = 1.0;
    double top_p = 0.95;
    int top_k = 20;
    double min_p = 0.0;
    bool enable_thinking = false;
    std::string reasoning_effort = "";
    uint64_t seed = 0;
    bool seed_set = false;
    std::string api_key;
    std::string served_name = "cyber-frost";
    std::string prompt = "Explain gradient descent in two concise sentences.";
    std::string device_index = "";
};

Args parse_args(int argc, char** argv) {
    Args a;
    int i = 1;
    if (i < argc && argv[i][0] != '-') a.mode = argv[i++];
    auto need = [&](int& idx) -> std::string {
        if (idx + 1 >= argc) throw std::runtime_error("Missing value for argument " + std::string(argv[idx]));
        return argv[++idx];
    };
    for (; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "-m" || s == "--model_dir" || s == "--model-dir") a.model_dir = need(i);
        else if (s == "--tokenizer_dir" || s == "--tokenizer-dir") a.tokenizer_dir = need(i);
        else if (s == "--pack_cache" || s == "--pack-cache") a.pack_cache = need(i);
        else if (s == "--host") a.host = need(i);
        else if (s == "--port") a.port = std::stoi(need(i));
        else if (s == "--max_ctx" || s == "--max-ctx" || s == "-c") a.max_ctx = std::stoi(need(i));
        else if (s == "--chunk_size" || s == "--chunk-size") a.chunk_size = std::stoi(need(i));
        else if (s == "--max_tokens" || s == "--max-new-tokens" || s == "-n") a.max_new_tokens = std::stoi(need(i));
        else if (s == "--num_draft_tokens" || s == "--num-draft-tokens" || s == "--mtp_draft") a.num_draft_tokens = std::stoi(need(i));
        else if (s == "--mtp") a.num_draft_tokens = std::getenv("STRIXWIN_DRAFT_TOKENS") ? std::atoi(std::getenv("STRIXWIN_DRAFT_TOKENS")) : 2;
        else if (s == "--temperature") a.temperature = std::stod(need(i));
        else if (s == "--top_p") a.top_p = std::stod(need(i));
        else if (s == "--top_k") a.top_k = std::stoi(need(i));
        else if (s == "--min_p") a.min_p = std::stod(need(i));
        else if (s == "--enable_thinking") a.enable_thinking = true;
        else if (s == "--reasoning_effort") a.reasoning_effort = need(i);
        else if (s == "--seed") { a.seed = std::stoull(need(i)); a.seed_set = true; }
        else if (s == "--api_key" || s == "--api-key") a.api_key = need(i);
        else if (s == "--served_model_name" || s == "--served-model-name") a.served_name = need(i);
        else if (s == "--prompt" || s == "-p") a.prompt = need(i);
    }
    if (a.model_dir.empty()) {
        a.model_dir = "C:/Users/hassa/.cache/huggingface/hub/models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw/snapshots/297ce0b3b9ee94b34f59fe441c65da8cc33548f6";
    }
    if (a.tokenizer_dir.empty()) {
        std::string cand = a.model_dir + "/tokenizer.json";
        std::ifstream tf(cand, std::ios::binary);
        if (tf.good()) a.tokenizer_dir = a.model_dir;
        else a.tokenizer_dir = "C:/Users/hassa/inference/.cyber-frost-stage";
    }
    if (a.pack_cache.empty()) a.pack_cache = "C:/Users/hassa/inference/strixWin/pack_cache";
    return a;
}

std::string json_error(const std::string& msg, const std::string& type = "invalid_request_error", int code = 400) {
    return "{\"error\":{\"message\":\"" + Json::escape_string(msg) + "\",\"type\":\"" + type +
           "\",\"code\":" + std::to_string(code) + "}}";
}

int64_t epoch_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string gen_id() {
    static std::mt19937_64 rng(std::random_device{}());
    std::ostringstream oss;
    oss << "chatcmpl-" << std::hex << rng();
    return oss.str();
}

struct Engine {
    Model model;
    Args args;
    std::mutex mtx;
    std::mt19937_64 rng;

    explicit Engine(const Args& a) : args(a), rng(a.seed_set ? a.seed : std::random_device{}()) {}

    struct GenResult {
        std::string content;
        std::string reasoning;
        std::string finish_reason = "length";
        int prompt_tokens = 0;
        int completion_tokens = 0;
        double prefill_s = 0, gen_s = 0;
    };

    static std::vector<std::string> parse_stop(const Json& body) {
        std::vector<std::string> out;
        if (body.has("stop")) {
            const Json& st = body.at("stop");
            if (st.is_string()) out.push_back(st.as_string());
            else if (st.is_array())
                for (const auto& v : st.arr) if (v.is_string()) out.push_back(v.as_string());
        }
        return out;
    }

    void generate(const std::vector<int64_t>& prompt_ids, int max_new, const SamplingConfig& scfg,
                  const std::vector<std::string>& stops, bool expect_thinking,
                  bool stream, const std::function<bool(const std::string& content, const std::string& reasoning)>& emit_delta,
                  GenResult& out, std::optional<uint64_t> seed_opt = std::nullopt) {
        (void)stream;
        std::lock_guard<std::mutex> lk(mtx);
        std::mt19937_64 local_rng(0);
        std::mt19937_64& active_rng = seed_opt.has_value() ? (local_rng.seed(*seed_opt), local_rng) : rng;
        out.finish_reason = "length";

        bool use_mtp_greedy = (scfg.temperature <= 1e-5 && args.num_draft_tokens > 0 && model.mtp_available());
        auto t0 = std::chrono::steady_clock::now();
        int64_t mtp_first_tok = -1;
        if (use_mtp_greedy) {
            model.prepare_mtp_prefill(prompt_ids);
            mtp_first_tok = model.mtp_begin_greedy();
        } else {
            model.reset_state();
            model.forward_chunk(prompt_ids, true);
        }
        auto t1 = std::chrono::steady_clock::now();
        out.prefill_s = std::chrono::duration<double>(t1 - t0).count();
        out.prompt_tokens = int(prompt_ids.size());

        std::vector<int64_t> stop_ids = {248046, 248044, int64_t(model.tokenizer().eos_token_id())};
        auto is_stop_id = [&](int64_t id) {
            for (int64_t s : stop_ids) if (s == id) return true;
            return false;
        };

        bool in_reasoning = expect_thinking;
        std::string pending_content_bytes, pending_reason_bytes;

        auto handle_tok = [&](int64_t tok) -> bool {
            if (is_stop_id(tok)) { out.finish_reason = "stop"; return false; }
            out.completion_tokens++;
            bool cur_is_reasoning = in_reasoning;
            if (tok == 248069) {
                in_reasoning = false;
                return true;
            }
            std::string piece = cur_is_reasoning
                ? model.tokenizer().decode_streaming_step(pending_reason_bytes, tok, true)
                : model.tokenizer().decode_streaming_step(pending_content_bytes, tok, true);
            if (piece.empty()) return true;
            std::string target = cur_is_reasoning ? out.reasoning : out.content;
            std::string combined = target + piece;
            size_t cut = std::string::npos;
            for (const auto& sw : stops) {
                if (sw.empty()) continue;
                size_t p = combined.find(sw);
                if (p != std::string::npos && (cut == std::string::npos || p < cut)) cut = p;
            }
            bool hit_stop = (cut != std::string::npos);
            if (hit_stop) combined.resize(cut);
            std::string emit_piece = combined.substr(target.size());
            if (cur_is_reasoning) out.reasoning = combined; else out.content = combined;
            if (!emit_piece.empty() && emit_delta) {
                if (!emit_delta(cur_is_reasoning ? "" : emit_piece, cur_is_reasoning ? emit_piece : "")) {
                    out.finish_reason = "cancelled";
                    return false;
                }
            }
            if (hit_stop) { out.finish_reason = "stop"; return false; }
            return true;
        };

        if (use_mtp_greedy) {
            if (mtp_first_tok >= 0) handle_tok(mtp_first_tok);
            while (out.completion_tokens < max_new && out.finish_reason == "length") {
                auto batch = model.mtp_speculative_round(args.num_draft_tokens, -1);
                if (batch.empty()) { out.finish_reason = "length"; break; }
                bool stop = false;
                for (int64_t tok : batch) {
                    if (!handle_tok(tok)) { stop = true; break; }
                    if (out.completion_tokens >= max_new) break;
                }
                if (stop) break;
            }
        } else if (scfg.temperature <= 1e-5) {
            int64_t tok = model.last_argmax_gpu();
            for (int step = 0; step < max_new; ++step) {
                if (!handle_tok(tok)) break;
                if (step + 1 < max_new && out.completion_tokens < max_new)
                    tok = model.forward_chunk_argmax_gpu({tok});
            }
        } else {
            for (int step = 0; step < max_new; ++step) {
                int64_t tok = sample_token(model.last_logits(), scfg, active_rng);
                if (!handle_tok(tok)) break;
                if (step + 1 < max_new && out.completion_tokens < max_new)
                    model.forward_chunk({tok}, true);
            }
        }
        // Flush incomplete UTF-8 tails
        std::string tail_r = model.tokenizer().flush_pending_bytes(pending_reason_bytes);
        std::string tail_c = model.tokenizer().flush_pending_bytes(pending_content_bytes);
        if (!tail_r.empty()) { out.reasoning += tail_r; if (emit_delta) emit_delta("", tail_r); }
        if (!tail_c.empty()) { out.content += tail_c; if (emit_delta) emit_delta(tail_c, ""); }
        out.gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    }
};

std::vector<ChatMessage> parse_messages(const Json& arr) {
    std::vector<ChatMessage> out;
    for (const auto& m : arr.arr) {
        ChatMessage cm;
        cm.role = m.at("role").as_string();
        if (m.has("content") && !m.at("content").is_null()) {
            const Json& c = m.at("content");
            if (c.is_string()) cm.content = c.as_string();
            else if (c.is_array()) {
                for (const auto& part : c.arr) {
                    if (part.is_string()) cm.content += part.as_string();
                    else if (part.is_object() && part.has("type") && part.at("type").is_string() &&
                             part.at("type").as_string() == "text" && part.has("text") && part.at("text").is_string())
                        cm.content += part.at("text").as_string();
                }
            }
        }
        if (m.has("reasoning_content") && m.at("reasoning_content").is_string()) {
            cm.reasoning_content = m.at("reasoning_content").as_string();
            cm.has_reasoning = true;
        } else if (m.has("reasoning") && m.at("reasoning").is_string()) {
            cm.reasoning_content = m.at("reasoning").as_string();
            cm.has_reasoning = true;
        }
        out.push_back(cm);
    }
    return out;
}

SamplingConfig sampling_from_request(const Json& body, const Args& a, std::mt19937_64&) {
    SamplingConfig s;
    s.temperature = body.has("temperature") ? body.at("temperature").as_double() : a.temperature;
    s.top_p = body.has("top_p") ? body.at("top_p").as_double() : a.top_p;
    s.top_k = body.has("top_k") ? body.at("top_k").as_int() : a.top_k;
    s.min_p = body.has("min_p") ? body.at("min_p").as_double() : a.min_p;
    return s;
}

std::string usage_json(int p, int c) {
    return "{\"prompt_tokens\":" + std::to_string(p) + ",\"completion_tokens\":" + std::to_string(c) +
           ",\"total_tokens\":" + std::to_string(p + c) + "}";
}

} // namespace

int main(int argc, char** argv) {
    Args args;
    try {
        args = parse_args(argc, argv);
        Engine engine(args);
        Model& model = engine.model;
        std::cout << "[strixwin] loading model from " << args.model_dir << "\n" << std::flush;
        model.load(args.model_dir, args.tokenizer_dir, args.pack_cache, args.max_ctx, args.chunk_size, -1);

        if (args.mode == "generate" || args.mode == "bench") {
            std::vector<ChatMessage> msgs;
            msgs.push_back({"user", args.prompt, "", false});
            std::vector<int64_t> ids = model.tokenizer().encode_chat(
                msgs, true, true, args.enable_thinking, args.reasoning_effort, true);
            std::cout << "prompt_tokens=" << ids.size() << "\n" << std::flush;
            auto t0 = std::chrono::steady_clock::now();
            std::vector<int64_t> gen;
            double pf = 0.0;
            if (args.temperature <= 1e-5 || args.num_draft_tokens > 0) {
                gen = model.generate_greedy(ids, args.max_new_tokens, args.num_draft_tokens);
                pf = model.prefill_wall_ms / 1000.0;
            } else {
                model.forward_chunk(ids, true);
                auto t1 = std::chrono::steady_clock::now();
                pf = std::chrono::duration<double>(t1 - t0).count();
                std::mt19937_64 rng(args.seed_set ? args.seed : 1);
                SamplingConfig scfg;
                scfg.temperature = args.temperature; scfg.top_p = args.top_p; scfg.top_k = args.top_k; scfg.min_p = args.min_p;
                for (int i = 0; i < args.max_new_tokens; ++i) {
                    int64_t t = sample_token(model.last_logits(), scfg, rng);
                    if (t == 248046 || t == 248044) break;
                    gen.push_back(t);
                    if (i + 1 < args.max_new_tokens) model.forward_chunk({t}, true);
                }
            }
            auto t2 = std::chrono::steady_clock::now();
            double total_s = std::chrono::duration<double>(t2 - t0).count();
            double gn = total_s > pf ? total_s - pf : total_s;
            std::cout << "prefill_s=" << pf << " prefill_tok_s=" << (double(ids.size()) / std::max(1e-6, pf))
                      << " decode_s=" << gn << " decode_tok_s=" << (gen.empty() ? 0.0 : double(gen.size()) / gn)
                      << "\n";
            std::cout << model.tokenizer().decode(gen, false) << "\n";
            std::fflush(stdout);
            return 0;
        }

        // Serve mode (model already loaded into engine.model)

        HttpServer server;
        std::atomic<bool> stop_flag(false);
        server.listen_and_run(args.host, args.port, [&](const HttpRequest& req, HttpResponse& resp) {
            if (args.api_key.size() && req.path.rfind("/v1/", 0) == 0) {
                std::string auth;
                auto it = req.headers.find("authorization");
                if (it != req.headers.end()) auth = it->second;
                if (auth != "Bearer " + args.api_key) {
                    resp.status = 401; resp.body = json_error("Invalid API key", "authentication_error", 401);
                    return;
                }
            }

            try {
                if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
                    resp.body = "{\"status\":\"ok\",\"model\":\"" + Json::escape_string(args.served_name) + "\",\"engine\":\"strixwin-vulkan\"}";
                    return;
                }
                if (req.method == "GET" && req.path == "/v1/models") {
                    resp.body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + Json::escape_string(args.served_name) +
                                "\",\"object\":\"model\",\"created\":" + std::to_string(epoch_now()) + ",\"owned_by\":\"strixwin\"}]}";
                    return;
                }
                if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/v1/completions")) {
                    resp.status = 404;
                    resp.body = json_error("Not found", "invalid_request_error", 404);
                    return;
                }

                Json body = parse_json(req.body);
                bool is_chat = (req.path == "/v1/chat/completions");
                std::vector<int64_t> prompt_ids;
                bool expect_think = false;
                if (is_chat) {
                    std::vector<ChatMessage> msgs = parse_messages(body.at("messages"));
                    bool et_set = args.enable_thinking || body.has("enable_thinking");
                    bool et = body.has("enable_thinking") ? body.at("enable_thinking").as_bool() : args.enable_thinking;
                    std::string effort = args.reasoning_effort;
                    if (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").is_object()) {
                        const Json& k = body.at("chat_template_kwargs");
                        if (k.has("enable_thinking")) { et_set = true; et = k.at("enable_thinking").as_bool(); }
                        if (k.has("reasoning_effort")) effort = k.at("reasoning_effort").as_string();
                    }
                    if (body.has("reasoning_effort")) effort = body.at("reasoning_effort").as_string();
                    prompt_ids = engine.model.tokenizer().encode_chat(msgs, true, et_set, et, effort, true);
                    expect_think = (et || (!et_set && effort != "off")) && effort != "off";
                    if (effort == "off" || (et_set && !et)) expect_think = false;
                } else {
                    if (!body.has("prompt") || !body.at("prompt").is_string())
                        throw std::runtime_error("prompt must be a string");
                    prompt_ids = engine.model.tokenizer().encode(body.at("prompt").as_string(), true);
                }

                int max_new = body.has("max_completion_tokens") ? int(body.at("max_completion_tokens").as_int())
                             : (body.has("max_tokens") ? int(body.at("max_tokens").as_int()) : args.max_new_tokens);
                int avail_ctx = args.max_ctx - int(prompt_ids.size());
                if (max_new > avail_ctx) max_new = std::max(1, avail_ctx);
                if (max_new < 1) throw std::runtime_error("Prompt exceeds context window");

                SamplingConfig scfg = sampling_from_request(body, args, engine.rng);
                std::vector<std::string> stops = Engine::parse_stop(body);
                bool stream = body.has("stream") && body.at("stream").as_bool();

                std::optional<uint64_t> seed_opt;
                if (body.has("seed") && !body.at("seed").is_null()) seed_opt = uint64_t(body.at("seed").as_int());

                if (!stream) {
                    Engine::GenResult r;
                    engine.generate(prompt_ids, max_new, scfg, stops, expect_think, false,
                                    nullptr, r, seed_opt);
                    std::cout << "[strixwin] req prompt_tokens=" << r.prompt_tokens << " completion_tokens=" << r.completion_tokens
                              << " prefill_tok_s=" << (r.prefill_s > 0 ? double(r.prompt_tokens) / r.prefill_s : 0.0)
                              << " decode_tok_s=" << (r.gen_s > 0 ? double(r.completion_tokens) / r.gen_s : 0.0)
                              << " finish=" << r.finish_reason << "\n" << std::flush;
                    std::string created = std::to_string(epoch_now());
                    if (is_chat) {
                        std::string msg = "{\"role\":\"assistant\",\"content\":\"" + Json::escape_string(r.content) + "\"";
                        if (!r.reasoning.empty()) msg += ",\"reasoning_content\":\"" + Json::escape_string(r.reasoning) + "\"";
                        msg += "}";
                        std::string finish = r.finish_reason == "length" ? "length" : "stop";
                        resp.body = "{\"id\":\"" + gen_id() + "\",\"object\":\"chat.completion\",\"created\":" + created +
                                    ",\"model\":\"" + Json::escape_string(args.served_name) + "\",\"choices\":[{\"index\":0,\"message\":" + msg +
                                    ",\"finish_reason\":\"" + finish + "\"}],\"usage\":" + usage_json(r.prompt_tokens, r.completion_tokens) + "}";
                    } else {
                        std::string finish = r.finish_reason == "length" ? "length" : "stop";
                        resp.body = "{\"id\":\"" + gen_id() + "\",\"object\":\"text_completion\",\"created\":" + created +
                                    ",\"model\":\"" + Json::escape_string(args.served_name) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                                    Json::escape_string(r.content) + "\",\"finish_reason\":\"" + finish + "\"}],\"usage\":" +
                                    usage_json(r.prompt_tokens, r.completion_tokens) + "}";
                    }
                    return;
                }

                resp.is_sse = true;
                resp.sse_runner = [&, prompt_ids, max_new, scfg, stops, expect_think, is_chat, seed_opt](const std::function<bool(const std::string&)>& emit) {
                    std::string cid = gen_id();
                    std::string created = std::to_string(epoch_now());
                    std::string model_s = Json::escape_string(args.served_name);

                    if (is_chat) {
                        std::string first = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created +
                                            ",\"model\":\"" + model_s + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}";
                        if (!emit(first)) return;
                    }
                    bool first_delta = true;
                    auto emit_delta = [&](const std::string& content, const std::string& reasoning) -> bool {
                        std::string delta = "{";
                        bool any_field = false;
                        if (first_delta) { delta += "\"role\":\"assistant\""; any_field = true; }
                        if (!content.empty()) {
                            if (any_field) delta += ",";
                            delta += "\"content\":\"" + Json::escape_string(content) + "\"";
                            any_field = true;
                        }
                        if (!reasoning.empty()) {
                            if (any_field) delta += ",";
                            delta += "\"reasoning_content\":\"" + Json::escape_string(reasoning) + "\"";
                            any_field = true;
                        }
                        delta += "}";
                        first_delta = false;
                        if (is_chat) {
                            return emit("{\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created +
                                        ",\"model\":\"" + model_s + "\",\"choices\":[{\"index\":0,\"delta\":" + delta + ",\"finish_reason\":null}]}");
                        }
                        return emit("{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" + created +
                                    ",\"model\":\"" + model_s + "\",\"choices\":[{\"index\":0,\"text\":\"" + Json::escape_string(content) +
                                    "\",\"finish_reason\":null}]}");
                    };

                    Engine::GenResult r;
                    engine.generate(prompt_ids, max_new, scfg, stops, expect_think, true, emit_delta, r, seed_opt);
                    std::cout << "[strixwin] stream req prompt_tokens=" << r.prompt_tokens << " completion_tokens=" << r.completion_tokens
                              << " prefill_tok_s=" << (r.prefill_s > 0 ? double(r.prompt_tokens) / r.prefill_s : 0.0)
                              << " decode_tok_s=" << (r.gen_s > 0 ? double(r.completion_tokens) / r.gen_s : 0.0)
                              << " finish=" << r.finish_reason << "\n" << std::flush;
                    std::string finish = r.finish_reason == "length" ? "length" : "stop";
                    std::string end_chunk;
                    if (is_chat) {
                        end_chunk = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created +
                                    ",\"model\":\"" + model_s + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish + "\"}]}";
                    } else {
                        end_chunk = "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" + created +
                                    ",\"model\":\"" + model_s + "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + finish + "\"}]}";
                    }
                    emit(end_chunk);
                };
            } catch (const std::exception& e) {
                resp.status = 400;
                resp.body = json_error(e.what(), "invalid_request_error", 400);
            }
        }, stop_flag);

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "strixwin fatal: " << e.what() << "\n";
        return 1;
    }
}
