#include "http_server.hpp"
#include "json.hpp"
#include "model.hpp"
#include "sampling.hpp"
#include "tool_parser.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <fstream>
#include <cstdlib>
#include <iomanip>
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
    bool prompt_lookup = false;
    bool dflash2 = false;
    std::string dflash2_dir;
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
        else if (s == "--prompt_lookup" || s == "--prompt-lookup") a.prompt_lookup = true;
        else if (s == "--dflash2") a.dflash2 = true;
        else if (s == "--dflash2_dir" || s == "--dflash2-dir") a.dflash2_dir = need(i);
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
    if (a.dflash2_dir.empty()) a.dflash2_dir = a.pack_cache + "/cyber_dflash2";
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
    std::mutex metrics_mtx;
    uint64_t metrics_requests = 0, metrics_errors = 0, metrics_in_flight = 0;
    uint64_t metrics_finish_stop = 0, metrics_finish_length = 0, metrics_finish_cancelled = 0;
    uint64_t metrics_prompt_tokens = 0, metrics_completion_tokens = 0;
    uint64_t metrics_prefix_cache_hits = 0, metrics_prefix_reused_tokens = 0;
    uint32_t metrics_last_prefix_reused_tokens = 0;
    double metrics_prefill_s = 0.0, metrics_decode_s = 0.0, metrics_ttft_s = 0.0;
    double metrics_last_prefill_s = 0.0, metrics_last_decode_s = 0.0, metrics_last_ttft_s = 0.0;
    int metrics_last_prompt_tokens = 0, metrics_last_completion_tokens = 0;
    bool metrics_live_active = false, metrics_live_in_prefill = false, metrics_live_decoding = false;
    bool metrics_live_ttft_recorded = false;
    int metrics_live_prompt_tokens = 0, metrics_live_completion_tokens = 0;
    uint32_t metrics_live_prefix_reused_tokens = 0;
    double metrics_live_prefill_s = 0.0, metrics_live_decode_s = 0.0, metrics_live_ttft_s = 0.0;
    std::chrono::steady_clock::time_point metrics_live_started{}, metrics_live_phase_started{};
    std::chrono::steady_clock::time_point metrics_started = std::chrono::steady_clock::now();

    explicit Engine(const Args& a) : args(a), rng(a.seed_set ? a.seed : std::random_device{}()) {}

    struct GenResult {
        std::string content;
        std::string reasoning;
        std::string finish_reason = "length";
        int prompt_tokens = 0;
        int completion_tokens = 0;
        uint32_t prefix_reused_tokens = 0;
        double prefill_s = 0, gen_s = 0, ttft_s = 0;
    };

    struct InFlightGuard {
        Engine& engine;
        bool completed = false;
        explicit InFlightGuard(Engine& e) : engine(e) {
            std::lock_guard<std::mutex> lk(engine.metrics_mtx);
            ++engine.metrics_in_flight;
        }
        ~InFlightGuard() {
            std::lock_guard<std::mutex> lk(engine.metrics_mtx);
            --engine.metrics_in_flight;
            if (!completed) ++engine.metrics_errors;
        }
    };

    void begin_live_metrics(std::chrono::steady_clock::time_point started, int prompt_tokens) {
        std::lock_guard<std::mutex> lk(metrics_mtx);
        metrics_live_active = true;
        metrics_live_in_prefill = true;
        metrics_live_decoding = false;
        metrics_live_ttft_recorded = false;
        metrics_live_prompt_tokens = prompt_tokens;
        metrics_live_completion_tokens = 0;
        metrics_live_prefix_reused_tokens = 0;
        metrics_live_prefill_s = metrics_live_decode_s = metrics_live_ttft_s = 0.0;
        metrics_live_started = metrics_live_phase_started = started;
    }

    void finish_live_prefill(uint32_t prefix_reused, double prefill_s,
                             std::chrono::steady_clock::time_point decode_started) {
        std::lock_guard<std::mutex> lk(metrics_mtx);
        metrics_live_prefix_reused_tokens = prefix_reused;
        metrics_live_prefill_s = prefill_s;
        metrics_live_in_prefill = false;
        metrics_live_decoding = true;
        metrics_live_phase_started = decode_started;
    }

    void update_live_tokens(int completion_tokens, bool ttft_recorded, double ttft_s) {
        std::lock_guard<std::mutex> lk(metrics_mtx);
        metrics_live_completion_tokens = completion_tokens;
        metrics_live_ttft_recorded = ttft_recorded;
        if (ttft_recorded) metrics_live_ttft_s = ttft_s;
    }

    void finish_live_decode(double decode_s) {
        std::lock_guard<std::mutex> lk(metrics_mtx);
        metrics_live_decode_s = decode_s;
        metrics_live_decoding = false;
    }

    void commit_live_metrics_locked(std::chrono::steady_clock::time_point now) {
        if (!metrics_live_active) return;
        double prefill_s = metrics_live_prefill_s;
        double decode_s = metrics_live_decode_s;
        if (metrics_live_in_prefill)
            prefill_s += std::chrono::duration<double>(now - metrics_live_phase_started).count();
        if (metrics_live_decoding)
            decode_s += std::chrono::duration<double>(now - metrics_live_phase_started).count();
        metrics_prompt_tokens += uint64_t(std::max(0, metrics_live_prompt_tokens));
        metrics_completion_tokens += uint64_t(std::max(0, metrics_live_completion_tokens));
        if (metrics_live_prefix_reused_tokens > 0) ++metrics_prefix_cache_hits;
        metrics_prefix_reused_tokens += metrics_live_prefix_reused_tokens;
        metrics_prefill_s += std::max(0.0, prefill_s);
        metrics_decode_s += std::max(0.0, decode_s);
        if (metrics_live_ttft_recorded) metrics_ttft_s += std::max(0.0, metrics_live_ttft_s);
        metrics_live_active = false;
        metrics_live_in_prefill = metrics_live_decoding = metrics_live_ttft_recorded = false;
    }

    struct LiveMetricsGuard {
        Engine& engine;
        LiveMetricsGuard(Engine& e, std::chrono::steady_clock::time_point started, int prompt_tokens) : engine(e) {
            engine.begin_live_metrics(started, prompt_tokens);
        }
        ~LiveMetricsGuard() {
            std::lock_guard<std::mutex> lk(engine.metrics_mtx);
            engine.commit_live_metrics_locked(std::chrono::steady_clock::now());
        }
    };

    void record_metrics(const GenResult& r) {
        std::lock_guard<std::mutex> lk(metrics_mtx);
        commit_live_metrics_locked(std::chrono::steady_clock::now());
        ++metrics_requests;
        if (r.finish_reason == "stop") ++metrics_finish_stop;
        else if (r.finish_reason == "cancelled") ++metrics_finish_cancelled;
        else ++metrics_finish_length;
        metrics_last_prefix_reused_tokens = r.prefix_reused_tokens;
        metrics_last_prompt_tokens = r.prompt_tokens;
        metrics_last_completion_tokens = r.completion_tokens;
        metrics_last_prefill_s = r.prefill_s;
        metrics_last_decode_s = r.gen_s;
        metrics_last_ttft_s = r.ttft_s;
    }

    std::string metrics_text() {
        std::lock_guard<std::mutex> lk(metrics_mtx);
        auto now = std::chrono::steady_clock::now();
        double uptime = std::chrono::duration<double>(now - metrics_started).count();
        double active_elapsed = metrics_live_active ? std::chrono::duration<double>(now - metrics_live_started).count() : 0.0;
        double active_prefill_s = metrics_live_active ? metrics_live_prefill_s : 0.0;
        double active_decode_s = metrics_live_active ? metrics_live_decode_s : 0.0;
        if (metrics_live_active && metrics_live_in_prefill)
            active_prefill_s += std::chrono::duration<double>(now - metrics_live_phase_started).count();
        if (metrics_live_active && metrics_live_decoding)
            active_decode_s += std::chrono::duration<double>(now - metrics_live_phase_started).count();
        int active_prompt_tokens = metrics_live_active ? metrics_live_prompt_tokens : 0;
        int active_completion_tokens = metrics_live_active ? metrics_live_completion_tokens : 0;
        uint32_t active_prefix_reused = metrics_live_active ? metrics_live_prefix_reused_tokens : 0;
        uint64_t prompt_tokens = metrics_prompt_tokens + uint64_t(std::max(0, active_prompt_tokens));
        uint64_t completion_tokens = metrics_completion_tokens + uint64_t(std::max(0, active_completion_tokens));
        uint64_t prefix_cache_hits = metrics_prefix_cache_hits + (active_prefix_reused > 0 ? 1u : 0u);
        uint64_t prefix_reused_tokens = metrics_prefix_reused_tokens + active_prefix_reused;
        double prefill_s = metrics_prefill_s + active_prefill_s;
        double decode_s = metrics_decode_s + active_decode_s;
        double active_ttft_s = 0.0;
        if (metrics_live_active)
            active_ttft_s = metrics_live_ttft_recorded ? metrics_live_ttft_s : active_elapsed;
        double ttft_s = metrics_ttft_s + (metrics_live_active && metrics_live_ttft_recorded ? metrics_live_ttft_s : 0.0);
        uint64_t ttft_count = metrics_requests + (metrics_live_active && metrics_live_ttft_recorded ? 1u : 0u);
        double prefill_rate = prefill_s > 0.0 ? prompt_tokens / prefill_s : 0.0;
        double decode_rate = decode_s > 0.0 ? completion_tokens / decode_s : 0.0;
        double active_prefill_rate = active_prefill_s > 0.0 ? active_prompt_tokens / active_prefill_s : 0.0;
        double active_decode_rate = active_decode_s > 0.0 ? active_completion_tokens / active_decode_s : 0.0;
        double last_prefill_rate = metrics_last_prefill_s > 0.0 ? metrics_last_prompt_tokens / metrics_last_prefill_s : 0.0;
        double last_decode_rate = metrics_last_decode_s > 0.0 ? metrics_last_completion_tokens / metrics_last_decode_s : 0.0;
        double average_ttft = ttft_count > 0 ? ttft_s / ttft_count : 0.0;
        bool flash_enabled = !std::getenv("STRIXWIN_OLD_QSA") && !std::getenv("STRIXWIN_OLD_PF_ATTN");
        std::ostringstream s;
        s << std::setprecision(8);
        s << "# HELP strixwin_info Build and model information.\n# TYPE strixwin_info gauge\n"
          << "strixwin_info{model=\"" << Json::escape_string(args.served_name)
          << "\",engine=\"strixwin-vulkan\",supports_vision=\"false\"} 1\n"
          << "# HELP strixwin_requests_total Completed inference requests.\n# TYPE strixwin_requests_total counter\n"
          << "strixwin_requests_total " << metrics_requests << "\n"
          << "# HELP strixwin_request_errors_total Inference requests ending with an error.\n# TYPE strixwin_request_errors_total counter\n"
          << "strixwin_request_errors_total " << metrics_errors << "\n"
          << "# HELP strixwin_requests_in_flight Requests currently being processed.\n# TYPE strixwin_requests_in_flight gauge\n"
          << "strixwin_requests_in_flight " << metrics_in_flight << "\n"
          << "# HELP strixwin_request_finish_total Completed requests by finish reason.\n# TYPE strixwin_request_finish_total counter\n"
          << "strixwin_request_finish_total{reason=\"stop\"} " << metrics_finish_stop << "\n"
          << "strixwin_request_finish_total{reason=\"length\"} " << metrics_finish_length << "\n"
          << "strixwin_request_finish_total{reason=\"cancelled\"} " << metrics_finish_cancelled << "\n"
          << "# HELP strixwin_prompt_tokens_total Prompt tokens accepted for processing, including active requests.\n# TYPE strixwin_prompt_tokens_total counter\n"
          << "strixwin_prompt_tokens_total " << prompt_tokens << "\n"
          << "# HELP strixwin_completion_tokens_total Completion tokens generated, including active requests.\n# TYPE strixwin_completion_tokens_total counter\n"
          << "strixwin_completion_tokens_total " << completion_tokens << "\n"
          << "# HELP strixwin_prefix_cache_hits_total Requests that reused a saved prompt prefix, including active requests.\n# TYPE strixwin_prefix_cache_hits_total counter\n"
          << "strixwin_prefix_cache_hits_total " << prefix_cache_hits << "\n"
          << "# HELP strixwin_prefix_reused_tokens_total Prompt tokens skipped through prefix-cache restoration, including active requests.\n# TYPE strixwin_prefix_reused_tokens_total counter\n"
          << "strixwin_prefix_reused_tokens_total " << prefix_reused_tokens << "\n"
          << "# HELP strixwin_last_prefix_reused_tokens Prompt tokens reused by the last completed request.\n# TYPE strixwin_last_prefix_reused_tokens gauge\n"
          << "strixwin_last_prefix_reused_tokens " << metrics_last_prefix_reused_tokens << "\n"
          << "# HELP strixwin_prefill_seconds_total Time spent in prefill, including active requests.\n# TYPE strixwin_prefill_seconds_total counter\n"
          << "strixwin_prefill_seconds_total " << prefill_s << "\n"
          << "# HELP strixwin_decode_seconds_total Time spent in decode, including active requests.\n# TYPE strixwin_decode_seconds_total counter\n"
          << "strixwin_decode_seconds_total " << decode_s << "\n"
          << "# HELP strixwin_prefill_tokens_per_second Aggregate prompt tokens per second, including active requests.\n# TYPE strixwin_prefill_tokens_per_second gauge\n"
          << "strixwin_prefill_tokens_per_second " << prefill_rate << "\n"
          << "# HELP strixwin_decode_tokens_per_second Aggregate completion tokens per second, including active requests.\n# TYPE strixwin_decode_tokens_per_second gauge\n"
          << "strixwin_decode_tokens_per_second " << decode_rate << "\n"
          << "# HELP strixwin_last_request_prefill_tokens_per_second Prefill rate of the last completed request.\n# TYPE strixwin_last_request_prefill_tokens_per_second gauge\n"
          << "strixwin_last_request_prefill_tokens_per_second " << last_prefill_rate << "\n"
          << "# HELP strixwin_last_request_decode_tokens_per_second Decode rate of the last completed request.\n# TYPE strixwin_last_request_decode_tokens_per_second gauge\n"
          << "strixwin_last_request_decode_tokens_per_second " << last_decode_rate << "\n"
          << "# HELP strixwin_time_to_first_token_seconds_total Cumulative time to the first generated token, including active requests after their first token.\n# TYPE strixwin_time_to_first_token_seconds_total counter\n"
          << "strixwin_time_to_first_token_seconds_total " << ttft_s << "\n"
          << "# HELP strixwin_average_time_to_first_token_seconds Average time to the first generated token, including active requests after their first token.\n# TYPE strixwin_average_time_to_first_token_seconds gauge\n"
          << "strixwin_average_time_to_first_token_seconds " << average_ttft << "\n"
          << "# HELP strixwin_last_time_to_first_token_seconds Time to the first token for the last completed request.\n# TYPE strixwin_last_time_to_first_token_seconds gauge\n"
          << "strixwin_last_time_to_first_token_seconds " << metrics_last_ttft_s << "\n"
          << "# HELP strixwin_active_request Whether one request currently owns the inference engine.\n# TYPE strixwin_active_request gauge\n"
          << "strixwin_active_request " << (metrics_live_active ? 1 : 0) << "\n"
          << "# HELP strixwin_active_request_decoding Whether the active request has completed prefill and is decoding.\n# TYPE strixwin_active_request_decoding gauge\n"
          << "strixwin_active_request_decoding " << (metrics_live_active && metrics_live_decoding ? 1 : 0) << "\n"
          << "# HELP strixwin_active_request_elapsed_seconds Elapsed time of the active request after engine acquisition.\n# TYPE strixwin_active_request_elapsed_seconds gauge\n"
          << "strixwin_active_request_elapsed_seconds " << active_elapsed << "\n"
          << "# HELP strixwin_active_request_prompt_tokens Prompt tokens in the active request.\n# TYPE strixwin_active_request_prompt_tokens gauge\n"
          << "strixwin_active_request_prompt_tokens " << active_prompt_tokens << "\n"
          << "# HELP strixwin_active_request_completion_tokens Completion tokens generated by the active request.\n# TYPE strixwin_active_request_completion_tokens gauge\n"
          << "strixwin_active_request_completion_tokens " << active_completion_tokens << "\n"
          << "# HELP strixwin_active_request_prefix_reused_tokens Prompt tokens reused by the active request.\n# TYPE strixwin_active_request_prefix_reused_tokens gauge\n"
          << "strixwin_active_request_prefix_reused_tokens " << active_prefix_reused << "\n"
          << "# HELP strixwin_active_request_prefill_seconds Prefill time of the active request.\n# TYPE strixwin_active_request_prefill_seconds gauge\n"
          << "strixwin_active_request_prefill_seconds " << active_prefill_s << "\n"
          << "# HELP strixwin_active_request_decode_seconds Decode time of the active request.\n# TYPE strixwin_active_request_decode_seconds gauge\n"
          << "strixwin_active_request_decode_seconds " << active_decode_s << "\n"
          << "# HELP strixwin_active_request_prefill_tokens_per_second Current prefill rate of the active request.\n# TYPE strixwin_active_request_prefill_tokens_per_second gauge\n"
          << "strixwin_active_request_prefill_tokens_per_second " << active_prefill_rate << "\n"
          << "# HELP strixwin_active_request_decode_tokens_per_second Current decode rate of the active request.\n# TYPE strixwin_active_request_decode_tokens_per_second gauge\n"
          << "strixwin_active_request_decode_tokens_per_second " << active_decode_rate << "\n"
          << "# HELP strixwin_active_request_time_to_first_token_seconds Elapsed wait for the first token, then the measured TTFT of the active request.\n# TYPE strixwin_active_request_time_to_first_token_seconds gauge\n"
          << "strixwin_active_request_time_to_first_token_seconds " << active_ttft_s << "\n"
          << "# HELP strixwin_flash_attention_enabled Whether online-softmax Vulkan attention is enabled.\n# TYPE strixwin_flash_attention_enabled gauge\n"
          << "strixwin_flash_attention_enabled " << (flash_enabled ? 1 : 0) << "\n"
          << "# HELP strixwin_context_length Configured serving context length.\n# TYPE strixwin_context_length gauge\n"
          << "strixwin_context_length " << args.max_ctx << "\n"
          << "# HELP strixwin_model_context_length Model maximum context length.\n# TYPE strixwin_model_context_length gauge\n"
          << "strixwin_model_context_length " << model.cfg.max_position_embeddings << "\n"
          << "# HELP strixwin_uptime_seconds Server uptime.\n# TYPE strixwin_uptime_seconds gauge\n"
          << "strixwin_uptime_seconds " << uptime << "\n";
        return s.str();
    }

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
                  GenResult& out, std::optional<uint64_t> seed_opt = std::nullopt,
                  const std::vector<uint32_t>& checkpoints = {}) {
        (void)stream;
        InFlightGuard metrics_guard(*this);
        std::lock_guard<std::mutex> lk(mtx);
        std::mt19937_64 local_rng(0);
        std::mt19937_64& active_rng = seed_opt.has_value() ? (local_rng.seed(*seed_opt), local_rng) : rng;
        out.finish_reason = "length";

        bool greedy = (scfg.temperature <= 1e-5);
        bool use_dflash_greedy = (greedy && args.dflash2 && model.dflash2_available());
        model.set_dflash2_active(use_dflash_greedy);
        bool gpu_sample = (!greedy && scfg.top_k > 0 && scfg.top_k <= 64 && !std::getenv("STRIXWIN_OLD_SAMPLING"));
        bool use_lookup_greedy = (greedy && args.prompt_lookup && !use_dflash_greedy);
        bool use_mtp = (!use_dflash_greedy && !use_lookup_greedy && args.num_draft_tokens > 0 && model.mtp_available());
        bool use_mtp_greedy = (greedy && use_mtp);
        bool use_mtp_sampled = (!greedy && use_mtp && scfg.top_k > 0 && scfg.top_k <= 64 &&
                                std::getenv("STRIXWIN_NO_SAMPLED_MTP") == nullptr);
        auto t0 = std::chrono::steady_clock::now();
        LiveMetricsGuard live_metrics_guard(*this, t0, int(prompt_ids.size()));
        bool ttft_recorded = false;
        int64_t mtp_first_tok = -1;
        model.prepare_prompt_prefill(prompt_ids, use_mtp, false, use_mtp_sampled || (!greedy && !gpu_sample), checkpoints);
        out.prefix_reused_tokens = model.last_prefix_reuse();
        if (use_dflash_greedy || use_mtp_greedy || use_lookup_greedy) {
            mtp_first_tok = model.mtp_begin_greedy();
        } else if (use_mtp_sampled) {
            mtp_first_tok = model.mtp_begin_sampled(scfg, active_rng);
        }
        auto t1 = std::chrono::steady_clock::now();
        out.prefill_s = std::chrono::duration<double>(t1 - t0).count();
        out.prompt_tokens = int(prompt_ids.size());
        finish_live_prefill(out.prefix_reused_tokens, out.prefill_s, t1);

        std::vector<int64_t> stop_ids = {248046, 248044, int64_t(model.tokenizer().eos_token_id())};
        auto is_stop_id = [&](int64_t id) {
            for (int64_t s : stop_ids) if (s == id) return true;
            return false;
        };

        bool in_reasoning = expect_thinking;
        std::string pending_content_bytes, pending_reason_bytes;

        auto handle_tok = [&](int64_t tok) -> bool {
            if (!ttft_recorded) {
                out.ttft_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                ttft_recorded = true;
            }
            if (is_stop_id(tok)) {
                update_live_tokens(out.completion_tokens, ttft_recorded, out.ttft_s);
                out.finish_reason = "stop";
                return false;
            }
            out.completion_tokens++;
            update_live_tokens(out.completion_tokens, ttft_recorded, out.ttft_s);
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

        bool prompt_cache_saved = false;
        auto save_prompt_after_first = [&]() {
            if (prompt_cache_saved) return;
            model.ensure_last_logits();
            model.save_prompt_prefix_cache(prompt_ids, use_mtp);
            prompt_cache_saved = true;
        };

        if (use_dflash_greedy) {
            if (mtp_first_tok >= 0) handle_tok(mtp_first_tok);
            save_prompt_after_first();
            while (out.completion_tokens < max_new && out.finish_reason == "length") {
                auto batch = model.dflash2_round();
                if (batch.empty()) { out.finish_reason = "length"; break; }
                bool stop = false;
                for (int64_t tok : batch) {
                    if (!handle_tok(tok)) { stop = true; break; }
                    if (out.completion_tokens >= max_new) break;
                }
                if (stop) break;
            }
        } else if (use_lookup_greedy) {
            int64_t current_tok = mtp_first_tok;
            if (current_tok >= 0) handle_tok(current_tok);
            save_prompt_after_first();
            while (out.completion_tokens < max_new && out.finish_reason == "length") {
                auto batch = model.lookup_speculative_round(3);
                if (batch.empty()) {
                    current_tok = model.forward_chunk_argmax_gpu({current_tok});
                    if (!handle_tok(current_tok)) break;
                    continue;
                }
                current_tok = batch.back();
                bool stop = false;
                for (int64_t tok : batch) {
                    if (!handle_tok(tok)) { stop = true; break; }
                    if (out.completion_tokens >= max_new) break;
                }
                if (stop) break;
            }
        } else if (use_mtp_greedy || use_mtp_sampled) {
            if (mtp_first_tok >= 0) handle_tok(mtp_first_tok);
            save_prompt_after_first();
            while (out.completion_tokens < max_new && out.finish_reason == "length") {
                auto batch = use_mtp_sampled
                    ? model.mtp_sampled_round(args.num_draft_tokens, scfg, active_rng)
                    : model.mtp_speculative_round(args.num_draft_tokens, -1);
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
            handle_tok(tok);
            save_prompt_after_first();
            for (int step = 1; step < max_new && out.completion_tokens < max_new && out.finish_reason == "length"; ++step) {
                tok = model.forward_chunk_argmax_gpu({tok});
                if (!handle_tok(tok)) break;
            }
        } else {
            std::vector<int> top_ids;
            std::vector<float> top_values;
            for (int step = 0; step < max_new; ++step) {
                int64_t tok;
                if (gpu_sample) {
                    model.last_logits_topk_gpu(top_ids, top_values, scfg.top_k);
                    tok = sample_topk_candidates(top_ids, top_values, scfg, active_rng);
                } else {
                    tok = sample_token(model.last_logits(), scfg, active_rng);
                }
                if (!handle_tok(tok)) break;
                if (step == 0) save_prompt_after_first();
                if (step + 1 < max_new && out.completion_tokens < max_new) {
                    if (gpu_sample) model.run_one_chunk({tok}, true, false, false, false);
                    else model.forward_chunk({tok}, true);
                }
            }
            save_prompt_after_first();
        }
        // Flush incomplete UTF-8 tails
        std::string tail_r = model.tokenizer().flush_pending_bytes(pending_reason_bytes);
        std::string tail_c = model.tokenizer().flush_pending_bytes(pending_content_bytes);
        if (!tail_r.empty()) { out.reasoning += tail_r; if (emit_delta) emit_delta("", tail_r); }
        if (!tail_c.empty()) { out.content += tail_c; if (emit_delta) emit_delta(tail_c, ""); }
        out.gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        finish_live_decode(out.gen_s);
        model.save_generation_cache(use_mtp);
        record_metrics(out);
        metrics_guard.completed = true;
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
                    if (part.is_string()) { cm.content += part.as_string(); continue; }
                    if (!part.is_object() || !part.has("type") || !part.at("type").is_string())
                        throw std::runtime_error("Each content part must be a string or an object with a type");
                    std::string type = part.at("type").as_string();
                    if (type == "text" && part.has("text") && part.at("text").is_string()) {
                        cm.content += part.at("text").as_string();
                    } else if (type == "image" || type == "image_url" || type == "video" || type == "video_url") {
                        throw std::runtime_error("Vision input is not implemented in this strixWin server; send text-only content");
                    } else if (type == "audio" || type == "audio_url") {
                        throw std::runtime_error("Audio input is not implemented in this strixWin server; send text-only content");
                    } else {
                        throw std::runtime_error("Unsupported content part type: " + type);
                    }
                }
            } else {
                throw std::runtime_error("Message content must be a string or an array of content parts");
            }
        }
        if (m.has("reasoning_content") && m.at("reasoning_content").is_string()) {
            cm.reasoning_content = m.at("reasoning_content").as_string();
            cm.has_reasoning = true;
        } else if (m.has("reasoning") && m.at("reasoning").is_string()) {
            cm.reasoning_content = m.at("reasoning").as_string();
            cm.has_reasoning = true;
        }
        if (m.has("tool_call_id") && m.at("tool_call_id").is_string()) cm.tool_call_id = m.at("tool_call_id").as_string();
        if (m.has("tool_calls")) {
            const Json& calls = m.at("tool_calls");
            if (!calls.is_array()) throw std::runtime_error("tool_calls must be an array");
            for (const Json& call : calls.arr) {
                ChatToolCall tc;
                if (call.has("id") && call.at("id").is_string()) tc.id = call.at("id").as_string();
                const Json& fn = call.has("function") ? call.at("function") : call;
                if (fn.has("name") && fn.at("name").is_string()) tc.name = fn.at("name").as_string();
                if (fn.has("arguments")) {
                    const Json& arguments = fn.at("arguments");
                    tc.arguments = arguments.is_string() ? parse_json(arguments.as_string()) : arguments;
                }
                cm.tool_calls.push_back(std::move(tc));
            }
        }
        out.push_back(std::move(cm));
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

std::string usage_json(int p, int c, uint32_t cached = 0) {
    return "{\"prompt_tokens\":" + std::to_string(p) + ",\"completion_tokens\":" + std::to_string(c) +
           ",\"total_tokens\":" + std::to_string(p + c) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached) + "}}";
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
        if (args.dflash2) model.enable_dflash2(args.dflash2_dir);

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
                gen = model.generate_greedy(ids, args.max_new_tokens, args.prompt_lookup ? -2 : args.num_draft_tokens);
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
                if (req.method == "GET" && req.path == "/metrics") {
                    resp.content_type = "text/plain; version=0.0.4; charset=utf-8";
                    resp.body = engine.metrics_text();
                    return;
                }
                if (req.method == "GET" && req.path == "/v1/models") {
                    std::ostringstream body_json;
                    body_json << "{\"object\":\"list\",\"data\":[{\"id\":\"" << Json::escape_string(args.served_name)
                              << "\",\"object\":\"model\",\"created\":" << epoch_now()
                              << ",\"owned_by\":\"strixwin\",\"architecture\":\"" << Json::escape_string(model.cfg.architecture)
                              << "\",\"context_length\":" << args.max_ctx
                              << ",\"max_model_context_length\":" << model.cfg.max_position_embeddings
                              << ",\"supports_vision\":false"
                              << ",\"model_vision_capable\":" << (model.cfg.model_vision_capable ? "true" : "false")
                              << ",\"model_audio_capable\":" << (model.cfg.model_audio_capable ? "true" : "false")
                              << ",\"supported_modalities\":[\"text\"]"
                              << ",\"chat_template\":\"qwen4\""
                              << ",\"flash_attention\":" << ((!std::getenv("STRIXWIN_OLD_QSA") && !std::getenv("STRIXWIN_OLD_PF_ATTN")) ? "true" : "false")
                              << ",\"attention_backend\":\"vulkan-online-softmax\"}]}";
                    resp.body = body_json.str();
                    return;
                }
                if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/v1/completions")) {
                    resp.status = 404;
                    resp.body = json_error("Not found", "invalid_request_error", 404);
                    return;
                }

                Json body = parse_json(req.body);
                bool is_chat = (req.path == "/v1/chat/completions");
                bool tools_enabled = false;
                std::vector<int64_t> prompt_ids;
                std::vector<uint32_t> prompt_checkpoints;
                bool expect_think = false;
                if (is_chat) {
                    std::vector<ChatMessage> msgs = parse_messages(body.at("messages"));
                    bool et_set = args.enable_thinking || body.has("enable_thinking");
                    bool et = body.has("enable_thinking") ? body.at("enable_thinking").as_bool() : args.enable_thinking;
                    bool add_generation_prompt = body.has("add_generation_prompt") ? body.at("add_generation_prompt").as_bool() : true;
                    bool preserve_thinking = body.has("preserve_thinking") ? body.at("preserve_thinking").as_bool() : true;
                    std::string effort = args.reasoning_effort;
                    if (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").is_object()) {
                        const Json& k = body.at("chat_template_kwargs");
                        if (k.has("enable_thinking")) { et_set = true; et = k.at("enable_thinking").as_bool(); }
                        if (k.has("reasoning_effort")) effort = k.at("reasoning_effort").as_string();
                        if (k.has("preserve_thinking")) preserve_thinking = k.at("preserve_thinking").as_bool();
                        if (k.has("add_generation_prompt")) add_generation_prompt = k.at("add_generation_prompt").as_bool();
                    }
                    if (body.has("reasoning_effort")) effort = body.at("reasoning_effort").as_string();
                    const Json* tools = body.has("tools") ? &body.at("tools") : nullptr;
                    if (body.has("tool_choice") && body.at("tool_choice").is_string() &&
                        body.at("tool_choice").as_string() == "none") tools = nullptr;
                    tools_enabled = tools && tools->is_array() && !tools->arr.empty();
                    prompt_ids = engine.model.tokenizer().encode_chat(msgs, add_generation_prompt, et_set, et, effort, preserve_thinking, tools, &prompt_checkpoints);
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
                                    nullptr, r, seed_opt, prompt_checkpoints);
                    std::cout << "[strixwin] req prompt_tokens=" << r.prompt_tokens << " completion_tokens=" << r.completion_tokens
                              << " prefix_reused_tokens=" << r.prefix_reused_tokens
                              << " ttft_s=" << r.ttft_s
                              << " prefill_tok_s=" << (r.prefill_s > 0 ? double(r.prompt_tokens) / r.prefill_s : 0.0)
                              << " decode_tok_s=" << (r.gen_s > 0 ? double(r.completion_tokens) / r.gen_s : 0.0)
                              << " finish=" << r.finish_reason << "\n" << std::flush;
                    std::string created = std::to_string(epoch_now());
                    std::string response_id = gen_id();
                    if (is_chat) {
                        ToolCallParseResult parsed;
                        parsed.content = r.content;
                        if (tools_enabled) parsed = parse_qwen_tool_calls(r.content);
                        const bool has_calls = !parsed.calls.empty();
                        std::string msg = "{\"role\":\"assistant\",\"content\":";
                        msg += parsed.content.empty() ? "null" : "\"" + Json::escape_string(parsed.content) + "\"";
                        if (has_calls) msg += ",\"tool_calls\":" + tool_calls_json(parsed.calls, response_id);
                        if (!r.reasoning.empty()) msg += ",\"reasoning_content\":\"" + Json::escape_string(r.reasoning) + "\"";
                        msg += "}";
                        std::string finish = has_calls ? "tool_calls" : (r.finish_reason == "length" ? "length" : "stop");
                        resp.body = "{\"id\":\"" + response_id + "\",\"object\":\"chat.completion\",\"created\":" + created +
                                    ",\"model\":\"" + Json::escape_string(args.served_name) + "\",\"choices\":[{\"index\":0,\"message\":" + msg +
                                    ",\"finish_reason\":\"" + finish + "\"}],\"usage\":" + usage_json(r.prompt_tokens, r.completion_tokens, r.prefix_reused_tokens) + "}";
                    } else {
                        std::string finish = r.finish_reason == "length" ? "length" : "stop";
                        resp.body = "{\"id\":\"" + response_id + "\",\"object\":\"text_completion\",\"created\":" + created +
                                    ",\"model\":\"" + Json::escape_string(args.served_name) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                                    Json::escape_string(r.content) + "\",\"finish_reason\":\"" + finish + "\"}],\"usage\":" +
                                    usage_json(r.prompt_tokens, r.completion_tokens, r.prefix_reused_tokens) + "}";
                    }
                    return;
                }

                resp.is_sse = true;
                resp.sse_runner = [&, prompt_ids, prompt_checkpoints, max_new, scfg, stops, expect_think, is_chat, seed_opt, tools_enabled](const std::function<bool(const std::string&)>& emit) {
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
                        if (tools_enabled && !content.empty()) return true;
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
                    engine.generate(prompt_ids, max_new, scfg, stops, expect_think, true, emit_delta, r, seed_opt, prompt_checkpoints);
                    std::cout << "[strixwin] stream req prompt_tokens=" << r.prompt_tokens << " completion_tokens=" << r.completion_tokens
                              << " prefix_reused_tokens=" << r.prefix_reused_tokens
                              << " ttft_s=" << r.ttft_s
                              << " prefill_tok_s=" << (r.prefill_s > 0 ? double(r.prompt_tokens) / r.prefill_s : 0.0)
                              << " decode_tok_s=" << (r.gen_s > 0 ? double(r.completion_tokens) / r.gen_s : 0.0)
                              << " finish=" << r.finish_reason << "\n" << std::flush;
                    ToolCallParseResult parsed;
                    parsed.content = r.content;
                    bool has_calls = false;
                    if (tools_enabled) {
                        parsed = parse_qwen_tool_calls(r.content);
                        has_calls = !parsed.calls.empty();
                        auto send_final_delta = [&](const std::string& delta) {
                            return emit("{\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created +
                                        ",\"model\":\"" + model_s + "\",\"choices\":[{\"index\":0,\"delta\":" + delta +
                                        ",\"finish_reason\":null}]}");
                        };
                        if (!parsed.content.empty()) {
                            std::string delta = "{";
                            if (first_delta) { delta += "\"role\":\"assistant\","; }
                            delta += "\"content\":\"" + Json::escape_string(parsed.content) + "\"}";
                            if (!send_final_delta(delta)) return;
                            first_delta = false;
                        }
                        if (has_calls) {
                            std::string delta = "{";
                            if (first_delta) { delta += "\"role\":\"assistant\","; }
                            delta += "\"tool_calls\":" + tool_calls_json(parsed.calls, cid, true) + "}";
                            if (!send_final_delta(delta)) return;
                            first_delta = false;
                        }
                    }
                    std::string finish = has_calls ? "tool_calls" : (r.finish_reason == "length" ? "length" : "stop");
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
