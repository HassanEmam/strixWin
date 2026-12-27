#include "model.hpp"
#include "dflash2.hpp"
#include "sampling_distribution.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_set>

#include "exl3.hpp"
#include "half.hpp"
#include "json.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

namespace strixwin {

namespace {

uint32_t align_u32(uint32_t v, uint32_t a) { return (v + a - 1u) / a * a; }
uint64_t align_u64(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

std::string join_path(const std::string& a, const std::string& b) {
    return (std::filesystem::path(a) / b).string();
}

uint64_t fnv1a_bytes(const void* data, size_t size, uint64_t hash = 1469598103934665603ull) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

} // namespace

class AsyncDiskWriter {
public:
    AsyncDiskWriter() : worker_([this] { run(); }) {}
    ~AsyncDiskWriter() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) worker_.join();
    }
    struct Segment {
        std::shared_ptr<GpuBuffer> buffer;
        uint64_t bytes = 0;
        uint64_t offset = 0;
    };
    bool enqueue(std::string path, std::vector<uint8_t>&& prefix, std::vector<Segment>&& segments,
                 uint64_t max_directory_bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_) return false;
        active_ = true;
        path_ = std::move(path);
        prefix_ = std::move(prefix);
        segments_ = std::move(segments);
        max_directory_bytes_ = max_directory_bytes;
        cv_.notify_one();
        return true;
    }
private:
    void run() {
        for (;;) {
            std::string path;
            std::vector<uint8_t> prefix;
            std::vector<Segment> segments;
            uint64_t max_bytes = 0;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [&] { return stop_ || active_; });
                if (stop_ && !active_) return;
                path = path_;
                prefix = std::move(prefix_);
                segments = std::move(segments_);
                max_bytes = max_directory_bytes_;
            }
            try {
                const std::filesystem::path final_path(path);
                const std::filesystem::path temp_path(path + ".tmp");
                {
                    std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
                    out.write(reinterpret_cast<const char*>(prefix.data()), std::streamsize(prefix.size()));
                    for (const auto& segment : segments) {
                        if (!segment.buffer->mapped) throw std::runtime_error("unmapped asynchronous prompt segment");
                        out.write(static_cast<const char*>(segment.buffer->mapped) + segment.offset, std::streamsize(segment.bytes));
                    }
                    out.flush();
                    if (!out) throw std::runtime_error("failed writing prompt cache spill");
                }
                std::filesystem::rename(temp_path, final_path);
                std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> files;
                uint64_t total = 0;
                for (const auto& item : std::filesystem::directory_iterator(final_path.parent_path())) {
                    if (!item.is_regular_file() || item.path().extension() != ".swprompt") continue;
                    const uint64_t size = item.file_size();
                    files.push_back({item.last_write_time(), item.path()});
                    total += size;
                }
                std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [time, old_path] : files) {
                    if (total <= max_bytes) break;
                    const uint64_t size = std::filesystem::file_size(old_path);
                    std::filesystem::remove(old_path);
                    total -= std::min(total, size);
                }
            } catch (const std::exception& e) {
                std::cerr << "[strixwin] prompt disk spill failed: " << e.what() << "\n";
                std::error_code ec;
                std::filesystem::remove(path + ".tmp", ec);
            }
            std::lock_guard<std::mutex> lock(mutex_);
            active_ = false;
            path_.clear();
        }
    }
    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread worker_;
    bool active_ = false, stop_ = false;
    std::string path_;
    std::vector<uint8_t> prefix_;
    std::vector<Segment> segments_;
    uint64_t max_directory_bytes_ = 0;
};

namespace {

std::vector<uint32_t> pack_u16_to_u32_raw(const void* src, size_t u16_count) {
    std::vector<uint32_t> out(u16_count / 2);
    std::memcpy(out.data(), src, u16_count * 2);
    return out;
}

} // namespace

ModelConfig ModelConfig::from_dir(const std::string& dir) {
    Json root = parse_json_file(join_path(dir, "config.json"));
    Json tc = root.at("text_config");
    ModelConfig c;
    if (root.has("architectures") && root.at("architectures").is_array() && !root.at("architectures").arr.empty())
        c.architecture = root.at("architectures").at(0).as_string();
    c.model_vision_capable = root.has("vision_config") && root.at("vision_config").is_object();
    c.model_audio_capable = root.has("audio_config") && root.at("audio_config").is_object();
    c.hidden_size = tc.at("hidden_size").as_int();
    c.num_hidden_layers = tc.at("num_hidden_layers").as_int();
    c.hc_mult = tc.value_or_int("hc_count", 4);
    c.hc_rank = 256;
    if (tc.has("hc_lowrank")) c.hc_rank = tc.at("hc_lowrank").as_int();
    c.num_experts = tc.at("num_experts").as_int();
    c.num_experts_per_tok = tc.at("num_experts_per_tok").as_int();
    c.moe_intermediate_size = tc.at("moe_intermediate_size").as_int();
    c.shared_expert_intermediate_size = tc.value_or_int("shared_expert_intermediate_size", c.moe_intermediate_size);
    c.num_q_heads = tc.at("num_attention_heads").as_int();
    c.num_kv_heads = tc.at("num_key_value_heads").as_int();
    c.head_dim = tc.at("head_dim").as_int();
    c.linear_num_key_heads = tc.at("linear_num_key_heads").as_int();
    c.linear_num_value_heads = tc.at("linear_num_value_heads").as_int();
    c.linear_key_head_dim = tc.at("linear_key_head_dim").as_int();
    c.linear_value_head_dim = tc.at("linear_value_head_dim").as_int();
    c.linear_conv_kernel = tc.value_or_int("linear_conv_kernel_dim", 4);
    c.indexer_n_heads = tc.at("indexer_n_heads").as_int();
    c.indexer_kv_heads = tc.at("indexer_kv_heads").as_int();
    c.indexer_head_dim = tc.at("indexer_head_dim").as_int();
    c.indexer_budget = tc.at("indexer_budget").as_int();
    c.indexer_compress_ratio = tc.at("indexer_compress_ratio").as_int();
    c.rms_norm_eps = float(tc.value_or_double("rms_norm_eps", 1e-6));
    if (tc.has("rope_parameters") && tc.at("rope_parameters").is_object()) {
        const Json& rp = tc.at("rope_parameters");
        if (rp.has("rope_theta")) c.rope_theta = float(rp.at("rope_theta").as_double());
        if (rp.has("partial_rotary_factor")) c.partial_rotary_factor = float(rp.at("partial_rotary_factor").as_double());
    }
    c.vocab_size = tc.at("vocab_size").as_int();
    c.max_position_embeddings = tc.at("max_position_embeddings").as_int();
    c.eos_token_id = int(tc.at("eos_token_id").as_int());
    c.ple_eos_token_id = c.eos_token_id;
    if (tc.has("ple_layer_ids") && !tc.at("ple_layer_ids").arr.empty())
        c.ple_layer_id_1based = tc.at("ple_layer_ids").at(0).as_int();
    c.ngram_size = tc.value_or_int("ngram_size", 3);
    c.heads_per_ngram = tc.value_or_int("heads_per_ngram", 8);
    c.ple_embed_dim = tc.value_or_int("ple_embed_dim", 2048);
    c.ple_conv_kernel_size = tc.value_or_int("ple_conv_kernel_size", 4);
    c.ple_conv_dilation = float(c.ngram_size);

    c.layer_is_full_attn.assign(size_t(c.num_hidden_layers), 0);
    if (tc.has("layer_types")) {
        const auto& lt = tc.at("layer_types").arr;
        for (int i = 0; i < c.num_hidden_layers && size_t(i) < lt.size(); ++i)
            c.layer_is_full_attn[size_t(i)] = (lt[size_t(i)].as_string() == "full_attention") ? 1 : 0;
    } else {
        int interval = tc.value_or_int("full_attention_interval", 4);
        for (int i = 0; i < c.num_hidden_layers; ++i)
            c.layer_is_full_attn[size_t(i)] = ((i + 1) % interval == 0) ? 1 : 0;
    }
    return c;
}

namespace {

uint32_t load_bits(const TensorView& tv) {
    return uint32_t(tv.shape[2]) / 16u;
}

} // namespace

Model::Model() = default;
Model::~Model() { disk_writer_.reset(); }

void Model::enable_dflash2(const std::string& dir) {
    dflash2_ = std::make_unique<DFlash2>(*this, dir);
}

std::vector<int64_t> Model::dflash2_round() {
    return dflash2_ ? dflash2_->speculative_round() : std::vector<int64_t>{};
}

void Model::load(const std::string& model_dir, const std::string& tokenizer_dir,
                 const std::string& pack_cache_dir, int max_ctx, int chunk_size, int device_index) {
    model_dir_ = model_dir;
    max_ctx_ = max_ctx;
    chunk_size_ = chunk_size;
    cfg = ModelConfig::from_dir(model_dir);

#ifdef _WIN32
    // Sibling serve_model.py default: ABOVE_NORMAL avoids ~12% MTP decode loss to host scheduler contention.
    if (!std::getenv("STRIXWIN_PRIORITY_NORMAL")) {
        SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
    }
#endif

    ctx_.init(std::getenv("STRIXWIN_VALIDATION") != nullptr, device_index);
    ctx_.gpu_timestamps_enabled = true;
    ctx_.skip_redundant_binds = true;
    ctx_.precreate_pipelines();
    tok_ = std::make_unique<Tokenizer>(tokenizer_dir);
    build_or_load_weights(pack_cache_dir);
    allocate_runtime_buffers();
    build_hc_q8_weights();
    build_draft_q8_weights();
    reset_state();
    if (std::getenv("STRIXWIN_PREFIX_CACHE_DISK")) {
        const char* dir_env = std::getenv("STRIXWIN_PREFIX_CACHE_DISK_DIR");
        prompt_disk_dir_ = dir_env ? dir_env : join_path(pack_cache_dir, "prompt_cache");
        std::filesystem::create_directories(prompt_disk_dir_);
        std::string key = std::filesystem::absolute(model_dir_).string() + "|" + cfg.architecture;
        for (const char* file : {"weights.pack", "manifest.json"}) {
            const auto path = std::filesystem::path(pack_cache_dir) / file;
            key += "|" + std::to_string(std::filesystem::file_size(path));
            key += "|" + std::to_string(std::filesystem::last_write_time(path).time_since_epoch().count());
        }
        prompt_disk_model_hash_ = fnv1a_bytes(key.data(), key.size());
        disk_writer_ = std::make_unique<AsyncDiskWriter>();
    }
}

void Model::build_or_load_weights(const std::string& pack_cache_dir) {
    auto t_start = std::chrono::steady_clock::now();
    std::filesystem::create_directories(pack_cache_dir);
    const std::string pack_bin_path = join_path(pack_cache_dir, "weights.pack");
    const std::string manifest_path = join_path(pack_cache_dir, "manifest.json");

    SafeTensorsDir st(model_dir_);
    cfg.hc_rank = 256;
    // Read hc rank from input_mix down weight shape if needed
    if (st.has("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.trellis")) {
        const auto& tr = st.get("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.trellis");
        cfg.hc_rank = int(tr.shape[1]) * 16;  // out features = rank (256)
    }

    struct PlannedExl3 { Exl3Ref ref; std::string prefix; size_t tr_bytes = 0; };
    struct PlannedDense { DenseRef ref; std::string name; int K = 0, N = 0; };
    struct PlannedVec { uint32_t off = 0; std::string name; size_t count = 0; };

    std::vector<PlannedExl3> p_exl3;
    std::vector<PlannedDense> p_dense;
    std::vector<PlannedVec> p_vec;

    uint32_t cur_tr_u32 = 0, cur_suh = 0, cur_svh = 0;
    uint32_t cur_weff_u32[2] = {0u, 0u};

    // Lightweight metadata-only EXL3 planner (reads headers, no weight copy)
    auto plan_exl3 = [&](const std::string& prefix) -> Exl3Ref {
        auto it = exl3_map_.find(prefix);
        if (it != exl3_map_.end()) return it->second;
        const TensorView& tr = st.get(prefix + ".trellis");
        Exl3Ref r;
        r.K = uint32_t(tr.shape[0]) * 16u;
        r.N = uint32_t(tr.shape[1]) * 16u;
        r.bits = load_bits(tr);
        r.cb = st.has(prefix + ".mcg") ? 1u : (st.has(prefix + ".mul1") ? 2u : 0u);
        cur_tr_u32 = align_u32(cur_tr_u32, 64);
        r.tr_u32 = cur_tr_u32;
        uint32_t tr_u32_words = uint32_t(tr.numel() / 2);
        cur_tr_u32 += tr_u32_words;
        cur_suh = align_u32(cur_suh, 64);
        r.suh_off = cur_suh;
        cur_suh += uint32_t(tr.shape[0] * 16);
        cur_svh = align_u32(cur_svh, 64);
        r.svh_off = cur_svh;
        cur_svh += uint32_t(tr.shape[1] * 16);
        int wp = (uint64_t(cur_weff_u32[0]) * 4ull > 3400000000ull) ? 1 : 0;
        r.weff_buf = uint32_t(wp);
        r.weff_u32_off = align_u32(cur_weff_u32[wp], 64);
        uint64_t wu32 = (uint64_t(r.K) * uint64_t(r.N)) / 2ull;
        cur_weff_u32[wp] = align_u32(uint32_t(uint64_t(cur_weff_u32[wp]) + wu32), 64);
        exl3_map_[prefix] = r;
        PlannedExl3 pe; pe.ref = r; pe.prefix = prefix; pe.tr_bytes = tr.nbytes;
        p_exl3.push_back(std::move(pe));
        return r;
    };

    uint32_t cur_dense_f = 0, cur_vec_f = 0;
    auto plan_dense_t = [&](const std::string& name) -> DenseRef {
        auto it = dense_map_.find(name);
        if (it != dense_map_.end()) return it->second;
        const TensorView& tv = st.get(name);
        DenseRef r;
        r.N = uint32_t(tv.shape[0]);  // out features
        r.K = uint32_t(tv.shape[1]);  // in features
        cur_dense_f = align_u32(cur_dense_f, 64);
        r.w_off = cur_dense_f;
        cur_dense_f += r.K * r.N;
        dense_map_[name] = r;
        PlannedDense pd; pd.ref = r; pd.name = name; pd.K = int(r.K); pd.N = int(r.N);
        p_dense.push_back(std::move(pd));
        return r;
    };

    auto plan_vec = [&](const std::string& name) -> uint32_t {
        auto it = vec_map_.find(name);
        if (it != vec_map_.end()) return it->second;
        const TensorView& tv = st.get(name);
        cur_vec_f = align_u32(cur_vec_f, 64);
        uint32_t off = cur_vec_f;
        cur_vec_f += uint32_t(tv.numel());
        vec_map_[name] = off;
        PlannedVec pv; pv.off = off; pv.name = name; pv.count = tv.numel();
        p_vec.push_back(std::move(pv));
        return off;
    };

    // Build block descriptors: trunk 0..N-1, then MTP block (index num_hidden_layers) if present
    struct BlockDesc { int layer_idx; std::string bprefix; bool full; std::string mlp_prefix; };
    std::vector<BlockDesc> bdesc;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string lp = "model.language_model.layers." + std::to_string(l);
        bdesc.push_back({l, lp, cfg.layer_is_full_attn[size_t(l)] == 1, lp + ".mlp"});
    }
    has_mtp_ = st.has("mtp.layers.0.mlp.shared_expert.gate_proj.trellis");
    if (has_mtp_)
        bdesc.push_back({cfg.num_hidden_layers, "mtp.layers.0", true, "mtp.layers.0.mlp"});

    blocks_.resize(bdesc.size());
    moe_tables_.resize(bdesc.size());
    gdn_slot_of_block_.assign(bdesc.size(), -1);
    attn_slot_of_block_.assign(bdesc.size(), -1);

    // Plan block-level weights
    int gdn_count = 0, attn_count = 0;
    std::vector<HCRef> pending_hc;  // store directly in blocks_

    struct ExpertMetaPlan {
        std::vector<uint32_t> gate_off_u32, gate_bits, up_off_u32, up_bits, dn_off_u32, dn_bits;
        uint32_t slab_u32_size = 0;
    };
    std::vector<ExpertMetaPlan> expert_meta(bdesc.size());

    uint32_t cur_meta_u32 = 0, cur_msuh = 0, cur_msvh = 0;

    auto plan_hc = [&](HCRef& hc, const std::string& hp, bool use_combine) {
        hc.norm_w_off = plan_vec(hp + ".hc_norm.weight");
        hc.has_combine = use_combine ? 1u : 0u;
        if (use_combine) hc.inject_off = plan_vec(hp + ".block_inject_weight.weight");
        std::string dname = hp + ".input_mix_weight_down";
        std::string uname = hp + ".input_mix_weight_up";
        if (st.has(dname + ".trellis")) {
            hc.is_exl3 = true;
            hc.down_exl3 = plan_exl3(dname);
            hc.up_exl3 = plan_exl3(uname);
        } else {
            hc.is_exl3 = false;
            hc.down_dense = plan_dense_t(dname + ".weight");
            hc.up_dense = plan_dense_t(uname + ".weight");
        }
    };

    auto plan_moe_meta = [&](size_t bi, const std::string& mlp_prefix) {
        MoELayerTables& mt = moe_tables_[bi];
        mt.cb = st.has(mlp_prefix + ".experts.0.gate_proj.mcg") ? 1u : 0u;
        ExpertMetaPlan& emp = expert_meta[bi];
        emp.gate_off_u32.resize(cfg.num_experts); emp.gate_bits.resize(cfg.num_experts);
        emp.up_off_u32.resize(cfg.num_experts); emp.up_bits.resize(cfg.num_experts);
        emp.dn_off_u32.resize(cfg.num_experts); emp.dn_bits.resize(cfg.num_experts);

        uint32_t slab_u32 = 0;
        auto do_proj = [&](const char* proj, std::vector<uint32_t>& offs, std::vector<uint32_t>& bits,
                          uint32_t& off_tab_off, uint32_t& bits_tab_off, uint32_t& suh_off, uint32_t& svh_off,
                          uint32_t& cur_suh_c, uint32_t& cur_svh_c) {
            for (int e = 0; e < cfg.num_experts; ++e) {
                std::string p = mlp_prefix + ".experts." + std::to_string(e) + "." + proj;
                const TensorView& tr = st.get(p + ".trellis");
                slab_u32 = align_u32(slab_u32, 64);  // 256-byte aligned u32 offset
                offs[size_t(e)] = slab_u32;
                bits[size_t(e)] = load_bits(tr);
                slab_u32 += uint32_t(tr.numel() / 2);
            }
            cur_meta_u32 = align_u32(cur_meta_u32, 64);
            off_tab_off = cur_meta_u32;
            cur_meta_u32 += uint32_t(cfg.num_experts);
            cur_meta_u32 = align_u32(cur_meta_u32, 64);
            bits_tab_off = cur_meta_u32;
            cur_meta_u32 += uint32_t(cfg.num_experts);

            const TensorView& suh0 = st.get(mlp_prefix + ".experts.0." + proj + ".suh");
            const TensorView& svh0 = st.get(mlp_prefix + ".experts.0." + proj + ".svh");
            uint32_t suh_len = uint32_t(suh0.numel());
            uint32_t svh_len = uint32_t(svh0.numel());
            cur_suh_c = align_u32(cur_suh_c, 64);
            suh_off = cur_suh_c;
            cur_suh_c += suh_len * uint32_t(cfg.num_experts);
            cur_svh_c = align_u32(cur_svh_c, 64);
            svh_off = cur_svh_c;
            cur_svh_c += svh_len * uint32_t(cfg.num_experts);
        };

        do_proj("gate_proj", emp.gate_off_u32, emp.gate_bits, mt.gate_off_tab_off, mt.gate_bits_tab_off, mt.gate_suh_off, mt.gate_svh_off, cur_msuh, cur_msvh);
        do_proj("up_proj", emp.up_off_u32, emp.up_bits, mt.up_off_tab_off, mt.up_bits_tab_off, mt.up_suh_off, mt.up_svh_off, cur_msuh, cur_msvh);
        do_proj("down_proj", emp.dn_off_u32, emp.dn_bits, mt.dn_off_tab_off, mt.dn_bits_tab_off, mt.dn_suh_off, mt.dn_svh_off, cur_msuh, cur_msvh);
        auto uni_bits = [](const std::vector<uint32_t>& v) -> uint32_t {
            if (v.empty()) return 0u;
            for (uint32_t x : v) if (x != v[0]) return 0u;
            return v[0];
        };
        mt.gate_bits_u = uni_bits(emp.gate_bits);
        mt.up_bits_u = uni_bits(emp.up_bits);
        mt.dn_bits_u = uni_bits(emp.dn_bits);
        emp.slab_u32_size = align_u32(slab_u32, 64);
    };

    for (size_t bi = 0; bi < bdesc.size(); ++bi) {
        BlockWeights& bw = blocks_[bi];
        bw.layer_idx = bdesc[bi].layer_idx;
        bw.is_full_attn = bdesc[bi].full;
        bw.block_prefix = bdesc[bi].bprefix;
        bw.mlp_prefix = bdesc[bi].mlp_prefix;
        const std::string& bp = bw.block_prefix;

        plan_hc(bw.attn_hc, bp + ".attn_hyper_connection", true);
        plan_hc(bw.mlp_hc, bp + ".mlp_hyper_connection", true);

        if (!bw.is_full_attn) {
            gdn_slot_of_block_[bi] = gdn_count++;
            bw.gdn_qkv = plan_exl3(bp + ".linear_attn.in_proj_qkv");
            bw.gdn_z = plan_exl3(bp + ".linear_attn.in_proj_z");
            bw.gdn_out = plan_exl3(bp + ".linear_attn.out_proj");
            bw.gdn_a = plan_dense_t(bp + ".linear_attn.in_proj_a.weight");
            bw.gdn_b = plan_dense_t(bp + ".linear_attn.in_proj_b.weight");
            bw.conv_w_off = plan_vec(bp + ".linear_attn.conv1d.weight");
            bw.dt_bias_off = plan_vec(bp + ".linear_attn.dt_bias");
            bw.a_log_off = plan_vec(bp + ".linear_attn.A_log");
            bw.gdn_norm_w_off = plan_vec(bp + ".linear_attn.norm.weight");
        } else {
            attn_slot_of_block_[bi] = attn_count++;
            bw.q_proj = plan_exl3(bp + ".self_attn.q_proj");
            bw.k_proj = plan_exl3(bp + ".self_attn.k_proj");
            bw.v_proj = plan_exl3(bp + ".self_attn.v_proj");
            bw.o_proj = plan_exl3(bp + ".self_attn.o_proj");
            bw.idx_qk_proj = plan_exl3(bp + ".self_attn.indexer.index_qk_proj");
            bw.q_norm_w_off = plan_vec(bp + ".self_attn.q_norm.weight");
            bw.k_norm_w_off = plan_vec(bp + ".self_attn.k_norm.weight");
            bw.idx_q_ln_w_off = plan_vec(bp + ".self_attn.indexer.q_layernorm.weight");
            bw.idx_k_ln_w_off = plan_vec(bp + ".self_attn.indexer.k_layernorm.weight");
        }

        bw.router_gate = plan_dense_t(bw.mlp_prefix + ".gate.weight");
        bw.shared_gate = plan_dense_t(bw.mlp_prefix + ".shared_expert_gate.weight");
        bw.sh_gate = plan_exl3(bw.mlp_prefix + ".shared_expert.gate_proj");
        bw.sh_up = plan_exl3(bw.mlp_prefix + ".shared_expert.up_proj");
        bw.sh_down = plan_exl3(bw.mlp_prefix + ".shared_expert.down_proj");

        plan_moe_meta(bi, bw.mlp_prefix);
    }

    // PLE weights (trunk layer ple_layer_id_1based - 1)
    ple_layer_before_block_ = cfg.ple_layer_id_1based - 1;
    std::string ple_prefix = "model.language_model.layers." + std::to_string(ple_layer_before_block_) + ".ple";
    has_ple_ = st.has(ple_prefix + ".key_proj.trellis");
    if (has_ple_) {
        ple_w_.key_proj = plan_exl3(ple_prefix + ".key_proj");
        ple_w_.value_proj = plan_exl3(ple_prefix + ".value_proj");
        ple_w_.norm_key_w_off = plan_vec(ple_prefix + ".norm_key.weight");
        ple_w_.norm_query_w_off = plan_vec(ple_prefix + ".norm_query.weight");
        ple_w_.norm_conv_w_off = plan_vec(ple_prefix + ".norm_conv.weight");
        ple_w_.conv_w_off = plan_vec(ple_prefix + ".conv1d.weight");
        auto mults = st.get(ple_prefix + ".ple_embedding.layer_multipliers").to_i64();
        auto offs = st.get(ple_prefix + ".ple_embedding.ngram_heads_offsets").to_i64();
        auto sizes = st.get(ple_prefix + ".ple_embedding.ngram_heads_vocab_sizes").to_i64();
        for (int i = 0; i < 3; ++i) ple_w_.multipliers[size_t(i)] = mults[size_t(i)];
        for (int i = 0; i < 16; ++i) {
            ple_w_.head_offsets[size_t(i)] = offs[size_t(i)];
            ple_w_.head_vocab_sizes[size_t(i)] = sizes[size_t(i)];
        }
    }

    lm_head_ = plan_exl3("lm_head");
    plan_hc(final_mixer_, "model.language_model.hyper_connection_mixer", false);
    final_mixer_.is_exl3 = false;

    if (has_mtp_) {
        plan_hc(mtp_mixer_, "mtp.hyper_connection_mixer", false);
        mtp_mixer_.is_exl3 = false;
        mtp_norm_emb_w_off_ = plan_vec("mtp.pre_fc_norm_embedding.weight");
        mtp_norm_hid_w_off_ = plan_vec("mtp.pre_fc_norm_hidden.weight");
        mtp_fc_hid_ = plan_dense_t("mtp.fc_hidden.weight");
        mtp_fc_emb_ = plan_dense_t("mtp.fc_embedding.weight");
    }

    // PLE chunk layout (14 buffers, 10 original shards per chunk)
    const TensorView& ple_sh0 = st.get(ple_prefix + ".ple_embedding.ngram_embedding.shard_0.weight");
    uint32_t rows_per_shard = uint32_t(ple_sh0.shape[0]);
    ple_chunk_rows_ = 10u * rows_per_shard;
    ple_max_valid_row_ = 128u * rows_per_shard;

    // Embedding raw BF16 bytes -> GPU packed BF16 (2 per uint32) byte size = numel*2
    const TensorView& emb_tv = st.get("model.language_model.embed_tokens.weight");
    uint64_t emb_bytes = emb_tv.nbytes;

    std::vector<std::pair<std::string, uint64_t>> blob_sizes;
    blob_sizes.push_back({"exl3_trellis", uint64_t(cur_tr_u32) * 4ull});
    blob_sizes.push_back({"exl3_suh", uint64_t(cur_suh) * 4ull});
    blob_sizes.push_back({"exl3_svh", uint64_t(cur_svh) * 4ull});
    blob_sizes.push_back({"weff_w_0", uint64_t(cur_weff_u32[0]) * 4ull});
    blob_sizes.push_back({"weff_w_1", uint64_t(cur_weff_u32[1]) * 4ull});
    blob_sizes.push_back({"dense_w", uint64_t(cur_dense_f) * 4ull});
    blob_sizes.push_back({"vec_buf", uint64_t(cur_vec_f) * 4ull});
    blob_sizes.push_back({"meta_u32", uint64_t(cur_meta_u32) * 4ull});
    blob_sizes.push_back({"moe_suh", uint64_t(cur_msuh) * 4ull});
    blob_sizes.push_back({"moe_svh", uint64_t(cur_msvh) * 4ull});
    blob_sizes.push_back({"embed_bf16", emb_bytes});
    for (size_t bi = 0; bi < bdesc.size(); ++bi)
        blob_sizes.push_back({"expert_slab_" + std::to_string(bi), uint64_t(expert_meta[bi].slab_u32_size) * 4ull});
    for (int i = 0; i < 14; ++i)
        blob_sizes.push_back({"ple_chunk_" + std::to_string(i), uint64_t(ple_chunk_rows_) * 256ull});

    std::string tag = "strixwin-v3-weff-" + std::to_string(cfg.num_hidden_layers) + "-" +
                      std::to_string(cfg.vocab_size) + "-" + std::to_string(ple_chunk_rows_);

    // Allocate all global GPU buffers to planned sizes
    weff_w_buf_[0] = ctx_.create_buffer(std::max<uint64_t>(64ull, cur_weff_u32[0]) * 4ull);
    weff_w_buf_[1] = ctx_.create_buffer(std::max<uint64_t>(64ull, cur_weff_u32[1]) * 4ull);
    exl3_trellis_buf_ = ctx_.create_buffer(cur_tr_u32 * 4ull);
    exl3_suh_buf_ = ctx_.create_buffer(cur_suh * 4ull);
    exl3_svh_buf_ = ctx_.create_buffer(cur_svh * 4ull);
    dense_w_buf_ = ctx_.create_buffer(cur_dense_f * 4ull);
    vec_buf_ = ctx_.create_buffer(cur_vec_f * 4ull);
    meta_u32_buf_ = ctx_.create_buffer(cur_meta_u32 * 4ull);
    moe_suh_buf_ = ctx_.create_buffer(cur_msuh * 4ull);
    moe_svh_buf_ = ctx_.create_buffer(cur_msvh * 4ull);
    embed_bf16_buf_ = ctx_.create_buffer(emb_bytes);
    for (size_t bi = 0; bi < bdesc.size(); ++bi)
        moe_tables_[bi].trellis_slab = ctx_.create_buffer(uint64_t(expert_meta[bi].slab_u32_size) * 4ull);
    static const bool ple_vram_env = std::getenv("STRIXWIN_PLE_VRAM") != nullptr;
    ple_ssd_mode_ = !ple_vram_env && has_ple_ && cfg.ple_embed_dim == 16 * 128;
    ple_table_bufs_.clear();
    if (!ple_ssd_mode_) {
        for (int i = 0; i < 14; ++i)
            ple_table_bufs_.push_back(ctx_.create_buffer(uint64_t(ple_chunk_rows_) * 256ull));
    }

    // Target lookup helpers for GPU buffer + offsets used in upload phase
    auto gpu_ptr_for_blob = [&](const std::string& name) -> GpuBuffer* {
        if (name == "exl3_trellis") return exl3_trellis_buf_.get();
        if (name == "exl3_suh") return exl3_suh_buf_.get();
        if (name == "exl3_svh") return exl3_svh_buf_.get();
        if (name == "weff_w_0") return weff_w_buf_[0].get();
        if (name == "weff_w_1") return weff_w_buf_[1].get();
        if (name == "dense_w") return dense_w_buf_.get();
        if (name == "vec_buf") return vec_buf_.get();
        if (name == "meta_u32") return meta_u32_buf_.get();
        if (name == "moe_suh") return moe_suh_buf_.get();
        if (name == "moe_svh") return moe_svh_buf_.get();
        if (name == "embed_bf16") return embed_bf16_buf_.get();
        if (name.rfind("expert_slab_", 0) == 0) return moe_tables_[size_t(std::stoi(name.substr(12)))].trellis_slab.get();
        if (name.rfind("ple_chunk_", 0) == 0)
            return ple_table_bufs_.empty() ? nullptr : ple_table_bufs_[size_t(std::stoi(name.substr(10)))].get();
        throw std::runtime_error("Unknown blob name " + name);
    };

    // Check if valid pack cache exists
    bool use_pack = false;
    if (std::filesystem::exists(manifest_path) && std::filesystem::exists(pack_bin_path)) {
        try {
            Json man = parse_json_file(manifest_path);
            if (man.at("tag").as_string() == tag) {
                const Json& blobs = man.at("blobs");
                use_pack = true;
                for (const auto& bs : blob_sizes) {
                    if (!blobs.has(bs.first) || uint64_t(blobs.at(bs.first).at(1).as_int()) != bs.second) {
                        use_pack = false;
                        break;
                    }
                }
            }
        } catch (...) { use_pack = false; }
    }

    if (use_pack) {
        std::cout << "[strixwin] Loading weights from pack cache: " << pack_bin_path << "\n";
        MappedFile pack_file(pack_bin_path);
        Json man = parse_json_file(manifest_path);
        const Json& blobs = man.at("blobs");
        for (const auto& bs : blob_sizes) {
            if (ple_ssd_mode_ && bs.first.rfind("ple_chunk_", 0) == 0) continue;
            uint64_t off = uint64_t(blobs.at(bs.first).at(0).as_int());
            uint64_t sz = bs.second;
            GpuBuffer* dst = gpu_ptr_for_blob(bs.first);
            if (dst) ctx_.upload(*dst, pack_file.data + off, VkDeviceSize(sz));
        }
        if (ple_ssd_mode_) init_ple_ssd_mmap(pack_bin_path, manifest_path);
        return;
    }

    std::cout << "[strixwin] Building weights pack from EXL3 safetensors (first run)...\n";
    std::string tmp_pack = pack_bin_path + ".tmp";
    std::ofstream out(tmp_pack, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot write pack temp file: " + tmp_pack);
    uint64_t write_off = 0;
    Json blobs_json = Json::make_object();

    auto write_and_upload_blob = [&](const std::string& name, const void* host_data, uint64_t bytes) {
        out.write(reinterpret_cast<const char*>(host_data), std::streamsize(bytes));
        if (!out) throw std::runtime_error("Failed writing pack blob " + name);
        Json pair = Json::make_array();
        pair.arr.push_back(Json::make_int(int64_t(write_off)));
        pair.arr.push_back(Json::make_int(int64_t(bytes)));
        blobs_json.obj[name] = std::move(pair);
        write_off += bytes;

        GpuBuffer* dst = gpu_ptr_for_blob(name);
        if (dst) ctx_.upload(*dst, host_data, VkDeviceSize(bytes));
    };

    // 1. Global EXL3 trellis blob
    {
        std::vector<uint8_t> host(size_t(cur_tr_u32) * 4ull, 0);
        for (const auto& pe : p_exl3) {
            const TensorView& tr = st.get(pe.prefix + ".trellis");
            std::memcpy(host.data() + size_t(pe.ref.tr_u32) * 4ull, tr.data, pe.tr_bytes);
        }
        write_and_upload_blob("exl3_trellis", host.data(), host.size());
        std::vector<uint8_t>().swap(host);
    }
    // 2. suh / svh floats
    {
        std::vector<float> suh_h(cur_suh, 0.0f), svh_h(cur_svh, 0.0f);
        for (const auto& pe : p_exl3) {
            std::vector<float> s1 = st.get(pe.prefix + ".suh").to_f32();
            std::vector<float> s2 = st.get(pe.prefix + ".svh").to_f32();
            std::memcpy(suh_h.data() + pe.ref.suh_off, s1.data(), s1.size() * 4);
            std::memcpy(svh_h.data() + pe.ref.svh_off, s2.data(), s2.size() * 4);
        }
        write_and_upload_blob("exl3_suh", suh_h.data(), suh_h.size() * 4);
        write_and_upload_blob("exl3_svh", svh_h.data(), svh_h.size() * 4);
    }
    // 2b. Pre-decoded FP16 W_eff (half2 packed [N][K]) in two <4GB blobs
    {
        auto tw0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> wh0(cur_weff_u32[0], 0u), wh1(cur_weff_u32[1], 0u);
        std::vector<uint32_t>* wh[2] = {&wh0, &wh1};
        for (size_t i = 0; i < p_exl3.size(); ++i) {
            const auto& pe = p_exl3[i];
            Exl3Matrix m = load_exl3_matrix(st, pe.prefix);
            std::vector<uint32_t> h2 = exl3_dequantize_weight_half2(m);
            std::memcpy(wh[pe.ref.weff_buf]->data() + pe.ref.weff_u32_off, h2.data(), h2.size() * 4);
            if ((i + 1) % 40 == 0 || i + 1 == p_exl3.size()) {
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
                std::cout << "[strixwin] W_eff FP16 dequant " << (i + 1) << "/" << p_exl3.size() << " (" << sec << " s)\n" << std::flush;
            }
        }
        write_and_upload_blob("weff_w_0", wh0.data(), uint64_t(wh0.size()) * 4ull);
        write_and_upload_blob("weff_w_1", wh1.data(), uint64_t(wh1.size()) * 4ull);
        std::vector<uint32_t>().swap(wh0);
        std::vector<uint32_t>().swap(wh1);
    }

    // 3. Dense transposed FP32 weights
    {
        std::vector<float> dense_h(cur_dense_f, 0.0f);
        for (const auto& pd : p_dense) {
            const TensorView& tv = st.get(pd.name);
            std::vector<float> src = tv.to_f32();  // [out=N][in=K] row-major
            for (int k = 0; k < pd.K; ++k)
                for (int n = 0; n < pd.N; ++n)
                    dense_h[size_t(pd.ref.w_off) + size_t(k) * pd.N + n] = src[size_t(n) * pd.K + k];
        }
        write_and_upload_blob("dense_w", dense_h.data(), dense_h.size() * 4);
    }
    // 4. Vector buffer
    {
        std::vector<float> vec_h(cur_vec_f, 0.0f);
        for (const auto& pv : p_vec) {
            std::vector<float> src = st.get(pv.name).to_f32();
            std::memcpy(vec_h.data() + pv.off, src.data(), src.size() * 4);
        }
        write_and_upload_blob("vec_buf", vec_h.data(), vec_h.size() * 4);
    }
    // 5. Metadata tables, MoE suh and svh
    {
        std::vector<uint32_t> meta_h(cur_meta_u32, 0u);
        std::vector<float> msuh_h(cur_msuh, 0.0f), msvh_h(cur_msvh, 0.0f);
        for (size_t bi = 0; bi < bdesc.size(); ++bi) {
            const MoELayerTables& mt = moe_tables_[bi];
            const ExpertMetaPlan& emp = expert_meta[bi];
            std::memcpy(meta_h.data() + mt.gate_off_tab_off, emp.gate_off_u32.data(), emp.gate_off_u32.size() * 4);
            std::memcpy(meta_h.data() + mt.gate_bits_tab_off, emp.gate_bits.data(), emp.gate_bits.size() * 4);
            std::memcpy(meta_h.data() + mt.up_off_tab_off, emp.up_off_u32.data(), emp.up_off_u32.size() * 4);
            std::memcpy(meta_h.data() + mt.up_bits_tab_off, emp.up_bits.data(), emp.up_bits.size() * 4);
            std::memcpy(meta_h.data() + mt.dn_off_tab_off, emp.dn_off_u32.data(), emp.dn_off_u32.size() * 4);
            std::memcpy(meta_h.data() + mt.dn_bits_tab_off, emp.dn_bits.data(), emp.dn_bits.size() * 4);

            struct ProjSuh { const char* proj; uint32_t base_off; };
            ProjSuh suh_ps[3] = {{"gate_proj", mt.gate_suh_off}, {"up_proj", mt.up_suh_off}, {"down_proj", mt.dn_suh_off}};
            ProjSuh svh_ps[3] = {{"gate_proj", mt.gate_svh_off}, {"up_proj", mt.up_svh_off}, {"down_proj", mt.dn_svh_off}};
            for (int pi = 0; pi < 3; ++pi) {
                const char* proj = suh_ps[pi].proj;
                uint32_t sbase = suh_ps[pi].base_off;
                uint32_t vbase = svh_ps[pi].base_off;
                uint32_t slen = pi < 2 ? cfg.hidden_size : cfg.moe_intermediate_size;
                uint32_t vlen = pi < 2 ? cfg.moe_intermediate_size : cfg.hidden_size;
                for (int e = 0; e < cfg.num_experts; ++e) {
                    std::string p = bdesc[bi].mlp_prefix + ".experts." + std::to_string(e) + "." + proj;
                    std::vector<float> s1 = st.get(p + ".suh").to_f32();
                    std::vector<float> s2 = st.get(p + ".svh").to_f32();
                    std::memcpy(msuh_h.data() + sbase + size_t(e) * slen, s1.data(), size_t(slen) * 4);
                    std::memcpy(msvh_h.data() + vbase + size_t(e) * vlen, s2.data(), size_t(vlen) * 4);
                }
            }
        }
        write_and_upload_blob("meta_u32", meta_h.data(), meta_h.size() * 4);
        write_and_upload_blob("moe_suh", msuh_h.data(), msuh_h.size() * 4);
        write_and_upload_blob("moe_svh", msvh_h.data(), msvh_h.size() * 4);
    }

    // 6. Per-layer expert trellis slabs
    for (size_t bi = 0; bi < bdesc.size(); ++bi) {
        const ExpertMetaPlan& emp = expert_meta[bi];
        std::vector<uint32_t> slab(emp.slab_u32_size, 0u);
        struct PP { const char* proj; const std::vector<uint32_t>* offs; };
        PP pps[3] = {{"gate_proj", &emp.gate_off_u32}, {"up_proj", &emp.up_off_u32}, {"down_proj", &emp.dn_off_u32}};
        for (const auto& pp : pps) {
            for (int e = 0; e < cfg.num_experts; ++e) {
                std::string p = bdesc[bi].mlp_prefix + ".experts." + std::to_string(e) + "." + pp.proj;
                const TensorView& tr = st.get(p + ".trellis");
                std::memcpy(slab.data() + (*pp.offs)[size_t(e)], tr.data, tr.nbytes);
            }
        }
        write_and_upload_blob("expert_slab_" + std::to_string(bi), slab.data(), slab.size() * 4);
    }

    // 7. Embedding raw BF16 upload + blob
    {
        out.write(reinterpret_cast<const char*>(emb_tv.data), std::streamsize(emb_bytes));
        Json pair = Json::make_array();
        pair.arr.push_back(Json::make_int(int64_t(write_off)));
        pair.arr.push_back(Json::make_int(int64_t(emb_bytes)));
        blobs_json.obj["embed_bf16"] = std::move(pair);
        write_off += emb_bytes;
        ctx_.upload(*embed_bf16_buf_, emb_tv.data, VkDeviceSize(emb_bytes));
    }

    // 8. PLE 14 chunks (memcpy 10 original shards per chunk; last chunks padded with zeros)
    {
        std::vector<uint8_t> chunk_h(size_t(ple_chunk_rows_) * 256ull, 0);
        for (int c = 0; c < 14; ++c) {
            std::memset(chunk_h.data(), 0, chunk_h.size());
            for (int local_s = 0; local_s < 10; ++local_s) {
                int global_s = c * 10 + local_s;
                if (global_s >= 128) break;
                std::string key = ple_prefix + ".ple_embedding.ngram_embedding.shard_" + std::to_string(global_s) + ".weight";
                const TensorView& tv = st.get(key);
                std::memcpy(chunk_h.data() + size_t(local_s) * rows_per_shard * 256ull, tv.data, size_t(rows_per_shard) * 256ull);
            }
            write_and_upload_blob("ple_chunk_" + std::to_string(c), chunk_h.data(), chunk_h.size());
        }
        std::vector<uint8_t>().swap(chunk_h);
    }

    out.close();
    { std::error_code ec; std::filesystem::remove(pack_bin_path, ec); }
    if (std::rename(tmp_pack.c_str(), pack_bin_path.c_str()) != 0)
        throw std::runtime_error("Failed to finalize pack file");
    Json man = Json::make_object();
    man.obj["tag"] = Json::make_string(tag);
    man.obj["blobs"] = std::move(blobs_json);
    std::string tmp_man = manifest_path + ".tmp";
    {
        std::ofstream mf(tmp_man, std::ios::binary | std::ios::trunc);
        std::string dump = man.dump();
        mf.write(dump.data(), std::streamsize(dump.size()));
    }
    { std::error_code ec; std::filesystem::remove(manifest_path, ec); }
    std::rename(tmp_man.c_str(), manifest_path.c_str());

    if (ple_ssd_mode_) init_ple_ssd_mmap(pack_bin_path, manifest_path);

    auto t_end = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t_end - t_start).count();
    std::cout << "[strixwin] Pack built and weights uploaded in " << sec << " s\n";
}

void Model::init_ple_ssd_mmap(const std::string& pack_bin_path, const std::string& manifest_path) {
    ple_pack_mmap_ = std::make_unique<MappedFile>(pack_bin_path);
    Json man = parse_json_file(manifest_path);
    const Json& blobs = man.at("blobs");
    for (int i = 0; i < 14; ++i) {
        std::string key = "ple_chunk_" + std::to_string(i);
        uint64_t off = uint64_t(blobs.at(key).at(0).as_int());
        uint64_t sz = uint64_t(blobs.at(key).at(1).as_int());
        if (off + sz > ple_pack_mmap_->size) throw std::runtime_error("PLE blob out of pack bounds");
        ple_chunk_file_off_[size_t(i)] = off;
    }
    ple_ssd_ready_ = true;
    std::cout << "[strixwin] PLE ngram tables: streaming from SSD via read-only mmap (~45 GB on SSD, 0 VRAM allocated)\n" << std::flush;
}

namespace {
struct P16 {
    uint32_t u[16] = {0};
};
uint32_t f_to_u(float f) { uint32_t v; std::memcpy(&v, &f, 4); return v; }
float u_to_f(uint32_t v) { float f; std::memcpy(&f, &v, 4); return f; }
} // namespace

void Model::allocate_runtime_buffers() {
    const uint32_t M = uint32_t(chunk_size_);
    const uint32_t D = uint32_t(cfg.hidden_size);
    const uint32_t HD = uint32_t(cfg.hc_mult * cfg.hidden_size);  // 8192
    const uint32_t inter = uint32_t(cfg.moe_intermediate_size);   // 512
    const uint32_t top_k = uint32_t(cfg.num_experts_per_tok);     // 8
    const uint32_t R = M * top_k;

    streams_buf_ = ctx_.create_buffer(size_t(M) * HD * 4);
    gr_normed_buf_ = ctx_.create_buffer(size_t(M) * HD * 4);
    gr_mixed_buf_ = ctx_.create_buffer(size_t(M) * D * 4);
    gr_post_buf_ = ctx_.create_buffer(size_t(M) * cfg.hc_mult * 4);
    dm_buf_ = ctx_.create_buffer(size_t(M) * cfg.hc_rank * 4);
    t_buf_ = ctx_.create_buffer(size_t(M) * cfg.hc_rank * 4);
    wpre_buf_ = ctx_.create_buffer(size_t(M) * HD * 4);
    xh_scratch_ = ctx_.create_buffer(size_t(M) * HD * 4);
    xh_pair_buf_ = ctx_.create_buffer(2ull * 8 * 8192 * 4);
    uint32_t zh_floats = std::max<uint32_t>(M * HD, uint32_t(cfg.vocab_size));
    zh_scratch_ = ctx_.create_buffer(size_t(zh_floats) * 4);
    part_scratch_buf_ = ctx_.create_buffer(48ull * 1024 * 1024);
    moe_part_buf_ = ctx_.create_buffer(std::max<uint64_t>(80ull * 1024 * 1024, size_t(R) * std::max(D, inter) * 4ull));
    tok_ids_buf_ = ctx_.create_buffer(size_t(M) * 4);

    qkv_buf_ = ctx_.create_buffer(size_t(M) * 8192 * 4);
    z_buf_ = ctx_.create_buffer(size_t(M) * 4096 * 4);
    a_in_buf_ = ctx_.create_buffer(size_t(M) * 32 * 4);
    b_in_buf_ = ctx_.create_buffer(size_t(M) * 32 * 4);
    ba_out_buf_ = ctx_.create_buffer(size_t(M) * 64 * 4);
    gdn_core_buf_ = ctx_.create_buffer(size_t(M) * 4096 * 4);
    gdn_normed_buf_ = ctx_.create_buffer(size_t(M) * 4096 * 4);
    sub_out_buf_ = ctx_.create_buffer(size_t(M) * D * 4);

    qg_buf_ = ctx_.create_buffer(size_t(M) * 8192 * 4);
    k_in_buf_ = ctx_.create_buffer(size_t(M) * 512 * 4);
    v_in_buf_ = ctx_.create_buffer(size_t(M) * 512 * 4);
    q_out_buf_ = ctx_.create_buffer(size_t(M) * cfg.num_q_heads * cfg.head_dim * 4);
    attn_gate_buf_ = ctx_.create_buffer(size_t(M) * cfg.num_q_heads * cfg.head_dim * 4);
    attn_o_buf_ = ctx_.create_buffer(size_t(M) * cfg.num_q_heads * cfg.head_dim * 4);
    idx_qk_buf_ = ctx_.create_buffer(size_t(M) * 640 * 4);
    idx_q_buf_ = ctx_.create_buffer(size_t(M) * cfg.indexer_n_heads * cfg.indexer_head_dim * 4);

    uint32_t max_blocks = uint32_t(max_ctx_) / cfg.indexer_compress_ratio + 2;
    uint32_t mask_words = (max_blocks + 31u) / 32u;
    block_mask_buf_ = ctx_.create_buffer(size_t(M) * mask_words * 4);
    score_scratch_buf_ = ctx_.create_buffer(size_t(M) * max_blocks * 4);
    qsa_part_buf_ = ctx_.create_buffer(size_t(16) * 32 * 4 * 272 * 4);
    qsa_pf_index_stride_ = std::max(M + uint32_t(cfg.indexer_compress_ratio),
                                    2u * uint32_t(cfg.indexer_budget) + uint32_t(cfg.indexer_compress_ratio));
    size_t qsa_pf_pairs = (size_t(M) + 1u) / 2u;
    qsa_pf_count_buf_ = ctx_.create_buffer(qsa_pf_pairs * 4);
    qsa_pf_indices_buf_ = ctx_.create_buffer(qsa_pf_pairs * qsa_pf_index_stride_ * 4);
    qsa_pf_valid_buf_ = ctx_.create_buffer(qsa_pf_pairs * qsa_pf_index_stride_ * 4);

    moe_sorted_buf_ = ctx_.create_buffer(size_t(R) * 4 + 256);
    {
        uint64_t max_groups = uint64_t(R / 16u) + std::min<uint64_t>(uint64_t(cfg.num_experts), uint64_t(R)) + 16ull;
        moe_gdesc_buf_ = ctx_.create_buffer(max_groups * 16ull + 256);
    }
    router_sel_buf_ = ctx_.create_buffer(size_t(R) * 4);
    router_logits_buf_ = ctx_.create_buffer(size_t(M) * size_t(cfg.num_experts) * 4);
    router_w_buf_ = ctx_.create_buffer(size_t(R) * 4);
    moe_xh_buf_ = ctx_.create_buffer(size_t(R) * D * 2ull * 4);
    gate_out_buf_ = ctx_.create_buffer(size_t(R) * inter * 4);
    up_out_buf_ = ctx_.create_buffer(size_t(R) * inter * 4);
    down_out_buf_ = ctx_.create_buffer(size_t(R) * D * 4);
    moe_out_buf_ = ctx_.create_buffer(size_t(M) * D * 4);
    sh_g_buf_ = ctx_.create_buffer(size_t(M) * inter * 4);
    sh_u_buf_ = ctx_.create_buffer(size_t(M) * inter * 4);
    sh_down_buf_ = ctx_.create_buffer(size_t(M) * D * 4);
    sh_logit_buf_ = ctx_.create_buffer(size_t(M) * 4);
    x_fp16_buf_ = ctx_.create_buffer(size_t(M) * HD * 2ull);
    moe_gu_had_buf_ = ctx_.create_buffer(size_t(2) * R * D * 2ull);
    moe_gu_out_h_buf_ = ctx_.create_buffer(size_t(2) * R * inter * 2ull);
    moe_down_h_buf_ = ctx_.create_buffer(size_t(R) * D * 2ull);
    moe_ord_buf_ = ctx_.create_buffer(size_t(R) * 4ull);
    moe_inv_buf_ = ctx_.create_buffer(size_t(R) * 4ull);
    moe_wgdesc_buf_ = ctx_.create_buffer(65536ull * 4ull);

    ple_emb_buf_ = ctx_.create_buffer(size_t(M) * cfg.ple_embed_dim * 4);
    ple_key_buf_ = ctx_.create_buffer(size_t(M) * HD * 4);
    ple_key_n_buf_ = ctx_.create_buffer(size_t(M) * HD * 4);
    ple_val_buf_ = ctx_.create_buffer(size_t(M) * D * 4);
    ple_q_n_buf_ = ctx_.create_buffer(size_t(M) * HD * 4);
    ple_gated_buf_ = ctx_.create_buffer(size_t(M) * HD * 4);
    ple_nc_buf_ = ctx_.create_buffer(size_t(M) * HD * 4);
    ple_conv_state_buf_ = ctx_.create_buffer(size_t(8192) * 9 * 4);
    ngram_ids_buf_ = ctx_.create_buffer(size_t(M) * 16 * 4);

    logits_buf_ = ctx_.create_buffer(size_t(cfg.vocab_size) * 4);
    draft_logits_buf_ = ctx_.create_buffer(size_t(cfg.vocab_size) * 4);
    if (const char* dv = std::getenv("STRIXWIN_DRAFT_VOCAB")) {
        int v = std::atoi(dv);
        draft_v_cols_ = v > 0 ? uint32_t((v / 128) * 128) : 0u;
    }
    draft_tail_start_ = uint32_t((uint32_t(cfg.eos_token_id) / 128u) * 128u);
    if (draft_tail_start_ < draft_v_cols_) draft_v_cols_ = 0u;
    {
        std::vector<float> negf(size_t(cfg.vocab_size), -1e30f);
        ctx_.upload(*draft_logits_buf_, negf.data(), negf.size() * 4);
    }
    argmax_buf_ = ctx_.create_buffer(64);
    logits_topk_ids_buf_ = ctx_.create_buffer(16 * 64 * 4);
    logits_topk_vals_buf_ = ctx_.create_buffer(16 * 64 * 4);
    logits_topk_work_ids_buf_ = ctx_.create_buffer(16 * 64 * 64 * 4);
    logits_topk_work_vals_buf_ = ctx_.create_buffer(16 * 64 * 64 * 4);
    mixer_hidden_buf_ = ctx_.create_buffer(size_t(M) * D * 4);
    dummy_buf_ = ctx_.create_buffer(1024);
    uint32_t mt_cap = std::max<uint32_t>(uint32_t(chunk_size_), 64u);
    verify_logits_buf_ = ctx_.create_buffer(size_t(has_mtp_ ? 16u : 1u) * size_t(cfg.vocab_size) * 4);
    mtp_th_buf_ = ctx_.create_buffer(size_t(mt_cap) * HD * 4);
    mtp_normed_h_buf_ = ctx_.create_buffer(size_t(mt_cap) * HD * 4);
    mtp_h_out_buf_ = ctx_.create_buffer(size_t(mt_cap) * HD * 4);
    mtp_emb_raw_buf_ = ctx_.create_buffer(size_t(mt_cap) * D * 4);
    mtp_emb_n_buf_ = ctx_.create_buffer(size_t(mt_cap) * D * 4);
    mtp_emb_out_buf_ = ctx_.create_buffer(size_t(mt_cap) * D * 4);
    mtp_stack_keep_buf_ = ctx_.create_buffer(size_t(HD) * 4);
    codebook_lut_buf_ = ctx_.create_buffer(65536 * 4);
    {
        std::vector<float> lut(65536);
        for (int i = 0; i < 65536; ++i) lut[size_t(i)] = exl3_decode_codebook(1, uint16_t(i));
        ctx_.upload(*codebook_lut_buf_, lut.data(), 65536 * 4);
    }

    gdn_states_.clear();
    size_t num_gdn = 0;
    for (int s : gdn_slot_of_block_) if (s >= 0) ++num_gdn;
    gdn_states_.assign(num_gdn, GdnState{});
    for (size_t i = 0; i < num_gdn; ++i) {
        gdn_states_[i].conv_state = ctx_.create_buffer(size_t(8192) * (cfg.linear_conv_kernel - 1) * 4);
        gdn_states_[i].recur_state = ctx_.create_buffer(size_t(cfg.linear_num_value_heads) * cfg.linear_key_head_dim * cfg.linear_value_head_dim * 4);
    }
    if (has_mtp_) {
        uint32_t conv_f = 8192u * uint32_t(cfg.linear_conv_kernel - 1);
        uint32_t rec_f = uint32_t(cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim);
        gdn_hist_conv_slab_ = ctx_.create_buffer(uint64_t(num_gdn) * 16ull * conv_f * 4ull);
        gdn_hist_recur_slab_ = ctx_.create_buffer(uint64_t(num_gdn) * 16ull * rec_f * 4ull);
        ple_hist_slab_ = ctx_.create_buffer(16ull * 8192ull * 9ull * 4ull);
    }

    size_t num_attn = 0;
    for (int s : attn_slot_of_block_) if (s >= 0) ++num_attn;
    attn_states_.assign(num_attn, AttnState{});
    for (size_t i = 0; i < num_attn; ++i) {
        attn_states_[i].k_cache = ctx_.create_buffer(size_t(max_ctx_) * cfg.num_kv_heads * cfg.head_dim * 4);
        attn_states_[i].v_cache = ctx_.create_buffer(size_t(max_ctx_) * cfg.num_kv_heads * cfg.head_dim * 4);
        if (!std::getenv("STRIXWIN_OLD_QSA_H16")) {
            attn_states_[i].k_cache_h = ctx_.create_buffer(size_t(max_ctx_) * cfg.num_kv_heads * cfg.head_dim * 2);
            attn_states_[i].v_cache_h = ctx_.create_buffer(size_t(max_ctx_) * cfg.num_kv_heads * cfg.head_dim * 2);
        }
        attn_states_[i].idx_raw_k = ctx_.create_buffer(size_t(max_ctx_) * cfg.indexer_head_dim * 4);
        attn_states_[i].pooled_keys = ctx_.create_buffer(size_t(max_blocks) * cfg.indexer_head_dim * 4);
        attn_states_[i].pooled_done = 0;
    }
}

void Model::reset_state() {
    for (auto& gs : gdn_states_) {
        ctx_.fill_zero(*gs.conv_state);
        ctx_.fill_zero(*gs.recur_state);
    }
    ctx_.fill_zero(*ple_conv_state_buf_);
    for (auto& as : attn_states_) { as.pooled_done = 0; as.kv_h16_done = 0; }
    pos_ = 0;
    live_session_ = false;
    if (dflash2_) dflash2_->reset();
    last_chunk_rows_ = 0;
    hist_tokens_.clear();
    mtp_kv_synced_pos_ = 0;
    last_trunk_stacks_.clear();
    last_trunk_stack_base_ = 0;
    hc_pending_ = false;
    hc_pending_sub_out_ = nullptr;
    mtp_stats = MtpStats{};
    lookup_stats = LookupStats{};
    gpu_ms_accum = 0.0;
    wall_ms_accum = 0.0;
    last_logits_.assign(size_t(cfg.vocab_size), 0.0f);
    last_logits_ready_ = false;
    gpu_argmax_ready_ = false;
    ple_host_gathered_ = false;
}

void Model::prof_section(const char* label, const std::function<void()>& fn) {
    const char* tr_env = std::getenv("STRIXWIN_TRACE");
    bool trace_sections = (tr_env && tr_env[0] != 0);
    if (trace_sections) {
        fn();
        ctx_.trace_mark(label);
        return;
    }
    if (!prof_active_) { fn(); return; }
    fn();
    ctx_.submit_and_wait();
    prof_ms_[label] += ctx_.last_gpu_submit_ms;
    ctx_.begin_commands();
}

void Model::exl3_linear(const Exl3Ref& r, const GpuBuffer* in_buf, uint32_t in_off, uint32_t in_stride,
                        GpuBuffer* out_buf, uint32_t out_off, uint32_t out_stride, uint32_t M, bool barrier_after) {
    if (M == 0) return;
    static const bool ne_fp16 = std::getenv("STRIXWIN_NE_FP16") != nullptr;
    static const bool ne_trellis = std::getenv("STRIXWIN_EXL3_TRELLIS") != nullptr;
    static const bool old_prefill_gemv = std::getenv("STRIXWIN_OLD_PREFILL_GEMV") != nullptr;
    const bool old_wmma = std::getenv("STRIXWIN_OLD_WMMA") != nullptr;
    const bool old_small = std::getenv("STRIXWIN_OLD_SMALL_M") != nullptr;
    const bool small_short = r.K <= 512u || (r.N <= 640u && r.K >= 2048u);
    const bool small_medium = M >= 16u && M <= 64u && r.K >= 4096u && r.N <= 2048u;
    const bool small_m16 = !old_small && M >= 5u && M <= 16u && (small_short || small_medium);
    const bool small_m32 = !old_small && M > 16u && M <= 32u && (small_short || small_medium);
    const bool small_m64 = !old_small && M > 32u && M <= 64u && (small_short || small_medium);
    const bool small_tile = small_m16 || small_m32 || small_m64;
    if (!old_wmma && !ne_fp16 && (M >= 16u || small_tile) && weff_w_buf_[r.weff_buf] && r.K % 32u == 0u && r.N % 16u == 0u &&
        in_stride % 8u == 0u && in_stride <= uint32_t(cfg.hc_mult * cfg.hidden_size)) {
        const bool narrow_sk = r.N <= 256u && r.K >= 2048u && r.K % 128u == 0u;
        static const bool old_wmma_sk = std::getenv("STRIXWIN_OLD_WMMA_SK") != nullptr;
        const bool regular_narrow = narrow_sk && !old_wmma_sk && M >= 2048u && M % 128u == 0u;
        P16 cv{};
        cv.u[0] = M; cv.u[1] = r.K; cv.u[2] = in_off; cv.u[3] = in_stride; cv.u[4] = in_stride;
        ctx_.record_dispatch("f32_to_f16", cv.u, sizeof(cv.u), (r.K + 1023u) / 1024u, M, 1,
                             {{in_buf, 0}, {x_fp16_buf_.get(), 0}});
        P16 p{};
        p.u[0] = M; p.u[1] = r.K; p.u[2] = r.N;
        p.u[3] = 0; p.u[4] = out_off; p.u[5] = out_stride;
        p.u[6] = r.weff_u32_off; p.u[7] = in_stride; p.u[8] = 8u;
        if (small_tile) {
            uint32_t ksplit = !small_short ? 1u : (r.K <= 256u ? 1u : (r.K <= 512u ? 2u : (r.N <= 256u ? 16u : 8u)));
            while (ksplit > 1u && (r.K % ksplit != 0u || (r.K / ksplit) % 32u != 0u)) ksplit >>= 1u;
            const char* tile_pipe = small_m64 ? "wgemm_wmma_m64" : (small_m32 ? "wgemm_wmma_m32" : "wgemm_wmma_m16");
            p.u[8] = 0; p.u[9] = ksplit;
            if (ksplit > 1u) {
                p.u[4] = 0; p.u[5] = r.N;
                ctx_.record_dispatch(tile_pipe, p.u, sizeof(p.u), (r.N + 127u) / 128u, 1, ksplit,
                                     {{x_fp16_buf_.get(), 0}, {weff_w_buf_[r.weff_buf].get(), 0},
                                      {part_scratch_buf_.get(), 0}, {part_scratch_buf_.get(), 0}, {part_scratch_buf_.get(), 0}});
                P16 dr{};
                dr.u[0] = r.N; dr.u[1] = M; dr.u[2] = 0; dr.u[3] = out_off; dr.u[4] = out_stride; dr.u[5] = ksplit;
                ctx_.record_dispatch("dense_part_reduce", dr.u, sizeof(dr.u), (r.N + 63u) / 64u, M, 1,
                                     {{part_scratch_buf_.get(), 0}, {out_buf, 0}}, barrier_after);
            } else {
                ctx_.record_dispatch(tile_pipe, p.u, sizeof(p.u), (r.N + 127u) / 128u, 1, 1,
                                     {{x_fp16_buf_.get(), 0}, {weff_w_buf_[r.weff_buf].get(), 0}, {out_buf, 0}, {out_buf, 0}, {out_buf, 0}}, barrier_after);
            }
            return;
        }
        if (narrow_sk && !regular_narrow) {
            const uint32_t ksplit = (!old_wmma_sk && M >= 2048u) ? 2u : 4u;
            p.u[4] = 0; p.u[5] = r.N; p.u[9] = ksplit;
            ctx_.record_dispatch("wgemm_wmma_sk", p.u, sizeof(p.u), (r.N + 127u) / 128u, (M + 127u) / 128u, ksplit,
                                 {{x_fp16_buf_.get(), 0}, {weff_w_buf_[r.weff_buf].get(), 0},
                                  {part_scratch_buf_.get(), 0}, {part_scratch_buf_.get(), 0}, {part_scratch_buf_.get(), 0}});
            P16 dr{};
            dr.u[0] = r.N; dr.u[1] = M; dr.u[2] = 0; dr.u[3] = out_off; dr.u[4] = out_stride; dr.u[5] = ksplit;
            ctx_.record_dispatch("dense_part_reduce", dr.u, sizeof(dr.u), (r.N + 63u) / 64u, M, 1,
                                 {{part_scratch_buf_.get(), 0}, {out_buf, 0}}, barrier_after);
        } else {
            ctx_.record_dispatch("wgemm_wmma", p.u, sizeof(p.u), (r.N + 127u) / 128u, (M + 127u) / 128u, 1,
                                 {{x_fp16_buf_.get(), 0}, {weff_w_buf_[r.weff_buf].get(), 0}, {out_buf, 0}, {out_buf, 0}, {out_buf, 0}}, barrier_after);
        }
        return;
    }
    if (!old_prefill_gemv && !ne_fp16 && M >= 64u && weff_w_buf_[r.weff_buf] && r.K % 32u == 0u) {
        P16 p{};
        p.u[0] = M; p.u[1] = r.K; p.u[2] = r.N; p.u[3] = in_off; p.u[4] = out_off;
        p.u[5] = out_stride; p.u[6] = r.weff_u32_off; p.u[7] = in_stride;
        ctx_.record_dispatch("weff_gemm_t64", p.u, sizeof(p.u), (r.N + 63u) / 64u, (M + 63u) / 64u, 1,
                             {{in_buf, 0}, {weff_w_buf_[r.weff_buf].get(), 0}, {out_buf, 0}}, barrier_after);
        return;
    }
    if (!ne_fp16 && (ne_trellis || M <= 4u) && r.K % 128u == 0u && r.N % 16u == 0u && r.bits >= 1u && r.bits <= 8u) {
        uint32_t kt_count = r.K / 16u;
        uint32_t ks = (r.N <= 1024u) ? std::min(16u, std::max(4u, kt_count / 8u))
                     : ((r.N >= 8192u) ? 4u : 8u);
        ks = std::min(ks, std::max(1u, kt_count));
        const char* wave_pipe = r.bits == 3u ? "exl3_gemv_wave_b3"
            : r.bits == 4u ? "exl3_gemv_wave_b4"
            : r.bits == 6u ? "exl3_gemv_wave_b6" : "exl3_gemv_wave";
        for (uint32_t mb = 0; mb < M; mb += 4u) {
            uint32_t ms = std::min(4u, M - mb);
            P16 hi{};
            hi.u[0] = r.K; hi.u[1] = ms; hi.u[2] = in_off + mb * in_stride; hi.u[3] = r.suh_off; hi.u[4] = 0;
            hi.u[5] = in_stride; hi.u[6] = r.K;
            ctx_.record_dispatch("had_in", hi.u, sizeof(hi.u), (r.K + 127u) / 128u, ms, 1,
                                 {{in_buf, 0}, {exl3_suh_buf_.get(), 0}, {xh_scratch_.get(), 0}});

            P16 rg{};
            rg.u[0] = ms; rg.u[1] = r.K; rg.u[2] = r.N; rg.u[3] = r.bits; rg.u[4] = ks;
            rg.u[5] = r.tr_u32; rg.u[6] = 0; rg.u[7] = 0;
            rg.u[9] = r.tr_nt_stride ? r.tr_nt_stride : (r.N / 16u); rg.u[10] = r.K; rg.u[11] = r.cb;
            ctx_.record_dispatch(wave_pipe, rg.u, sizeof(rg.u), (r.N + 127u) / 128u, ks, 1,
                                 {{exl3_trellis_buf_.get(), 0}, {xh_scratch_.get(), 0},
                                  {part_scratch_buf_.get(), 0}, {codebook_lut_buf_.get(), 0}});

            P16 so{};
            so.u[0] = r.N; so.u[1] = ms; so.u[2] = 0; so.u[3] = r.svh_off;
            so.u[4] = out_off + mb * out_stride; so.u[5] = out_stride; so.u[6] = ks; so.u[7] = r.N;
            ctx_.record_dispatch("exl3_sum_had_out", so.u, sizeof(so.u), (r.N + 127u) / 128u, ms, 1,
                                 {{part_scratch_buf_.get(), 0}, {exl3_svh_buf_.get(), 0}, {out_buf, 0}}, barrier_after);
        }
        return;
    }
    if (!ne_trellis && weff_w_buf_[r.weff_buf]) {
        if (!old_small && M > 4u && M < 16u && r.N == uint32_t(cfg.vocab_size) && r.K % 32u == 0u) {
            for (uint32_t mb = 0; mb < M; mb += 8u) {
                uint32_t ms = std::min(8u, M - mb);
                P16 p{};
                p.u[0] = ms; p.u[1] = r.K; p.u[2] = r.N;
                p.u[3] = in_off + mb * in_stride; p.u[4] = out_off + mb * out_stride;
                p.u[5] = out_stride; p.u[6] = r.weff_u32_off; p.u[7] = in_stride;
                ctx_.record_dispatch("weff_gemv_b8", p.u, sizeof(p.u), (r.N + 3u) / 4u, 1, 1,
                                     {{weff_w_buf_[r.weff_buf].get(), 0}, {in_buf, 0}, {out_buf, 0}}, barrier_after);
            }
            return;
        }
        if (M == 1u || M == 2u) {
            P16 p{};
            p.u[0] = M; p.u[1] = r.K; p.u[2] = r.N;
            p.u[3] = in_off; p.u[4] = out_off;
            p.u[5] = out_stride; p.u[6] = r.weff_u32_off; p.u[7] = in_stride;
            ctx_.record_dispatch(M == 1u ? "weff_gemv_b4" : "weff_gemv_b2", p.u, sizeof(p.u), (r.N + 3u) / 4u, 1, 1,
                                 {{weff_w_buf_[r.weff_buf].get(), 0}, {in_buf, 0}, {out_buf, 0}}, barrier_after);
        } else {
            for (uint32_t mb = 0; mb < M; mb += 4u) {
                uint32_t ms = std::min(4u, M - mb);
                P16 p{};
                p.u[0] = ms; p.u[1] = r.K; p.u[2] = r.N;
                p.u[3] = in_off + mb * in_stride; p.u[4] = out_off + mb * out_stride;
                p.u[5] = out_stride; p.u[6] = r.weff_u32_off; p.u[7] = in_stride;
                ctx_.record_dispatch("weff_gemv_b4", p.u, sizeof(p.u), (r.N + 3u) / 4u, 1, 1,
                                     {{weff_w_buf_[r.weff_buf].get(), 0}, {in_buf, 0}, {out_buf, 0}}, barrier_after);
            }
        }
        return;
    }
    static const bool old_gemv = std::getenv("STRIXWIN_OLD_GEMV") != nullptr;
    static const uint32_t ks_env = []() { const char* s = std::getenv("STRIXWIN_GEMV_KS"); return s ? uint32_t(std::atoi(s)) : 0u; }();
    uint32_t kt_count = r.K / 16u;

    if (!old_gemv) {
        uint32_t ks = ks_env ? ks_env : std::max<uint32_t>(4u, std::min<uint32_t>(64u, 32768u / std::max<uint32_t>(64u, r.N)));
        ks = std::min(ks, std::max(1u, kt_count));
        for (uint32_t mb = 0; mb < M; mb += 8u) {
            uint32_t ms = std::min(8u, M - mb);
            uint32_t ks_local = ks;
            while (uint64_t(ks_local) * ms * r.N > 10ull * 1024ull * 1024ull && ks_local > 1u) ks_local >>= 1u;

            P16 hi{};
            hi.u[0] = r.K; hi.u[1] = ms; hi.u[2] = in_off + mb * in_stride; hi.u[3] = r.suh_off; hi.u[4] = 0;
            hi.u[5] = in_stride; hi.u[6] = r.K;
            ctx_.record_dispatch("had_in", hi.u, sizeof(hi.u), (r.K + 127u) / 128u, ms, 1,
                                 {{in_buf, 0}, {exl3_suh_buf_.get(), 0}, {xh_scratch_.get(), 0}});

            P16 rg{};
            rg.u[0] = ms; rg.u[1] = r.K; rg.u[2] = r.N; rg.u[3] = r.bits; rg.u[4] = ks_local;
            rg.u[5] = r.tr_u32; rg.u[6] = 0; rg.u[7] = 0;
            rg.u[9] = r.tr_nt_stride ? r.tr_nt_stride : (r.N / 16u); rg.u[10] = r.K;
            rg.u[11] = (r.cb == 1u) ? 1u : 0u;
            ctx_.record_dispatch("exl3_gemv_fast", rg.u, sizeof(rg.u), (r.N + 63u) / 64u, ks_local, 1,
                                 {{exl3_trellis_buf_.get(), 0}, {xh_scratch_.get(), 0},
                                  {part_scratch_buf_.get(), 0}, {codebook_lut_buf_.get(), 0}});

            P16 so{};
            so.u[0] = r.N; so.u[1] = ms; so.u[2] = 0; so.u[3] = r.svh_off;
            so.u[4] = out_off + mb * out_stride; so.u[5] = out_stride; so.u[6] = ks_local; so.u[7] = r.N;
            ctx_.record_dispatch("exl3_sum_had_out", so.u, sizeof(so.u), (r.N + 127u) / 128u, ms, 1,
                                 {{part_scratch_buf_.get(), 0}, {exl3_svh_buf_.get(), 0}, {out_buf, 0}}, barrier_after);
        }
        return;
    }

    uint32_t ks = (r.N <= 1024u) ? std::max(4u, std::min<uint32_t>(128u, 32768u / r.N)) : 32u;
    ks = std::min(ks, std::max(1u, kt_count));
    for (uint32_t mb = 0; mb < M; mb += 16u) {
        uint32_t ms = std::min(16u, M - mb);
        uint32_t ks_local = ks;
        while (uint64_t(ks_local) * ms * r.N > 12ull * 1024ull * 1024ull && ks_local > 1u) ks_local >>= 1u;

        P16 hi{};
        hi.u[0] = r.K; hi.u[1] = ms; hi.u[2] = in_off + mb * in_stride; hi.u[3] = r.suh_off; hi.u[4] = 0;
        hi.u[5] = in_stride; hi.u[6] = r.K;
        ctx_.record_dispatch("had_in", hi.u, sizeof(hi.u), (r.K + 127u) / 128u, ms, 1,
                             {{in_buf, 0}, {exl3_suh_buf_.get(), 0}, {xh_scratch_.get(), 0}});

        P16 rg{};
        rg.u[0] = ms; rg.u[1] = r.K; rg.u[2] = r.N; rg.u[3] = r.bits; rg.u[4] = ks;
        rg.u[4] = ks_local; rg.u[5] = r.tr_u32; rg.u[6] = 0; rg.u[7] = 0; rg.u[8] = r.N; rg.u[9] = r.N / 16u;
        ctx_.record_dispatch("exl3_gemv_reg", rg.u, sizeof(rg.u), (r.N + 63u) / 64u, ks_local, 1,
                             {{exl3_trellis_buf_.get(), 0}, {xh_scratch_.get(), 0},
                              {part_scratch_buf_.get(), 0}, {codebook_lut_buf_.get(), 0}});

        P16 so{};
        so.u[0] = r.N; so.u[1] = ms; so.u[2] = 0; so.u[3] = r.svh_off;
        so.u[4] = out_off + mb * out_stride; so.u[5] = out_stride; so.u[6] = ks_local; so.u[7] = r.N;
        ctx_.record_dispatch("exl3_sum_had_out", so.u, sizeof(so.u), (r.N + 127u) / 128u, ms, 1,
                             {{part_scratch_buf_.get(), 0}, {exl3_svh_buf_.get(), 0}, {out_buf, 0}}, barrier_after);
    }
}

bool Model::exl3_linear_pair(const Exl3Ref& a, const Exl3Ref& b, const GpuBuffer* in_buf, uint32_t in_off,
                             uint32_t in_stride, GpuBuffer* out_a, uint32_t out_a_off, uint32_t out_a_stride,
                             GpuBuffer* out_b, uint32_t out_b_off, uint32_t out_b_stride, uint32_t M, bool barrier_after) {
    static const bool old_pair = std::getenv("STRIXWIN_OLD_PAIR") != nullptr;
    static const bool ne_fp16_env = std::getenv("STRIXWIN_NE_FP16") != nullptr;
    if (old_pair || ne_fp16_env || M > 4u || a.K != b.K || a.bits != b.bits || a.cb != 1u ||
        a.N < b.N || a.K % 128u != 0u || a.N % 128u != 0u || b.N % 128u != 0u ||
        (a.bits != 3u && a.bits != 4u && a.bits != 6u)) return false;
    uint32_t kt_count = a.K / 16u;
    uint32_t ks = std::min(16u, std::max(4u, kt_count / 8u));
    ks = std::min(ks, std::max(1u, kt_count));
    P16 hp{};
    hp.u[0] = a.K; hp.u[1] = M; hp.u[2] = in_off; hp.u[3] = a.suh_off; hp.u[4] = 0;
    hp.u[5] = in_stride; hp.u[6] = a.K; hp.u[8] = b.suh_off;
    ctx_.record_dispatch("had_in_pair", hp.u, sizeof(hp.u), (a.K + 127u) / 128u, 2u * M, 1,
                         {{in_buf, 0}, {exl3_suh_buf_.get(), 0}, {xh_pair_buf_.get(), 0}});
    P16 rp{};
    rp.u[0] = M; rp.u[1] = a.K; rp.u[2] = a.N; rp.u[3] = a.bits; rp.u[4] = ks;
    rp.u[5] = a.tr_u32; rp.u[7] = 0; rp.u[8] = b.tr_u32;
    rp.u[9] = a.tr_nt_stride ? a.tr_nt_stride : (a.N / 16u); rp.u[10] = a.K; rp.u[11] = a.cb;
    rp.u[12] = b.tr_nt_stride ? b.tr_nt_stride : (b.N / 16u);
    ctx_.record_dispatch(a.bits == 3u ? "exl3_gemv_wave_pair_b3" : a.bits == 4u ? "exl3_gemv_wave_pair_b4" : "exl3_gemv_wave_pair_b6", rp.u, sizeof(rp.u),
                         (a.N + 127u) / 128u, ks, 2,
                         {{exl3_trellis_buf_.get(), 0}, {xh_pair_buf_.get(), 0},
                          {part_scratch_buf_.get(), 0}, {codebook_lut_buf_.get(), 0}});
    P16 sp{};
    sp.u[0] = a.N; sp.u[1] = M; sp.u[2] = b.N; sp.u[3] = a.svh_off; sp.u[4] = out_a_off; sp.u[5] = out_a_stride;
    sp.u[6] = ks; sp.u[8] = b.svh_off; sp.u[9] = out_b_off; sp.u[10] = out_b_stride;
    ctx_.record_dispatch("sum_had_pair", sp.u, sizeof(sp.u), (a.N + 127u) / 128u, M, 1,
                         {{part_scratch_buf_.get(), 0}, {exl3_svh_buf_.get(), 0}, {out_a, 0}, {out_b, 0}}, barrier_after);
    return true;
}

void Model::dense_linear(const DenseRef& r, const GpuBuffer* in_buf, uint32_t in_off, uint32_t in_stride,
                         GpuBuffer* out_buf, uint32_t out_off, uint32_t out_stride, uint32_t M,
                         const GpuBuffer* weights) {
    if (M == 0) return;
    const GpuBuffer* dense_weights = weights ? weights : dense_w_buf_.get();
    static const bool old_dense = std::getenv("STRIXWIN_OLD_DENSE") != nullptr;
    if (!old_dense && ((M <= 16u && r.N <= 64u) || (M <= 4u && r.N <= 256u))) {
        P16 dw{};
        dw.u[0] = M; dw.u[1] = r.K; dw.u[2] = r.N; dw.u[3] = in_off; dw.u[4] = r.w_off;
        dw.u[5] = out_off; dw.u[6] = in_stride; dw.u[7] = out_stride; dw.u[8] = r.N;
        ctx_.record_dispatch("dense_wg", dw.u, sizeof(dw.u), r.N, M, 1,
                             {{in_buf, 0}, {dense_weights, 0}, {out_buf, 0}});
        return;
    }
    if (!old_dense && M > 16u && r.N <= 2048u) {
        P16 ds{};
        ds.u[0] = M; ds.u[1] = r.K; ds.u[2] = r.N; ds.u[3] = in_off; ds.u[4] = r.w_off;
        ds.u[5] = out_off; ds.u[6] = in_stride; ds.u[7] = out_stride; ds.u[8] = r.N;
        ctx_.record_dispatch("dense_small", ds.u, sizeof(ds.u), (r.N + 127u) / 128u, M, 1,
                             {{in_buf, 0}, {dense_weights, 0}, {out_buf, 0}});
        return;
    }
    if (r.N <= 4096u) {
        uint32_t ks = std::min(uint32_t(r.K), std::min(32u, std::max(4u, 8192u / std::max<uint32_t>(1u, r.N))));
        ks = std::max(1u, std::min(ks, uint32_t(r.K)));
        for (uint32_t mb = 0; mb < M; mb += 16u) {
            uint32_t ms = std::min(16u, M - mb);
            uint32_t ks_local = ks;
            while (uint64_t(ks_local) * ms * r.N > 8ull * 1024ull * 1024ull && ks_local > 1u) ks_local >>= 1u;
            P16 dg{};
            dg.u[0] = ms; dg.u[1] = r.K; dg.u[2] = r.N; dg.u[3] = in_off + mb * in_stride; dg.u[4] = r.w_off;
            dg.u[5] = ks_local; dg.u[6] = in_stride; dg.u[7] = 0; dg.u[8] = r.N;
            ctx_.record_dispatch("dense_gemv_reg", dg.u, sizeof(dg.u), (r.N + 63u) / 64u, ks_local, 1,
                                 {{in_buf, 0}, {dense_weights, 0}, {part_scratch_buf_.get(), 0}});
            P16 dr{};
            dr.u[0] = r.N; dr.u[1] = ms; dr.u[2] = 0; dr.u[3] = out_off + mb * out_stride;
            dr.u[4] = out_stride; dr.u[5] = ks_local;
            ctx_.record_dispatch("dense_part_reduce", dr.u, sizeof(dr.u), (r.N + 63u) / 64u, ms, 1,
                                 {{part_scratch_buf_.get(), 0}, {out_buf, 0}});
        }
        return;
    }
    P16 p{};
    p.u[0] = M; p.u[1] = r.K; p.u[2] = r.N; p.u[3] = in_off; p.u[4] = r.w_off; p.u[5] = out_off;
    p.u[6] = in_stride; p.u[7] = out_stride; p.u[8] = r.N;
    ctx_.record_dispatch("dense_gemm", p.u, sizeof(p.u), (r.N + 63u) / 64u, (M + 15u) / 16u, 1,
                         {{in_buf, 0}, {dense_weights, 0}, {out_buf, 0}});
}

void Model::build_hc_q8_weights() {
    static const bool disabled = std::getenv("STRIXWIN_OLD_HC_MIX") != nullptr;
    if (disabled) return;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<HCRef*> sites;
    for (auto& b : blocks_) {
        if (b.attn_hc.is_exl3 && b.attn_hc.has_combine != 0u) sites.push_back(&b.attn_hc);
        if (b.mlp_hc.is_exl3 && b.mlp_hc.has_combine != 0u) sites.push_back(&b.mlp_hc);
    }
    for (HCRef* hm : {&final_mixer_, &mtp_mixer_}) {
        if (hm->is_exl3 && hm->has_combine != 0u) sites.push_back(hm);
    }
    if (sites.empty()) return;

    const uint32_t H = uint32_t(cfg.hc_mult), D = uint32_t(cfg.hidden_size);
    const uint32_t rank = uint32_t(cfg.hc_rank);
    uint32_t cur_fn_uv = 0, cur_fn_sc = 0, cur_up_uv = 0, cur_up_sc = 0;
    for (HCRef* hc : sites) {
        if (hc->down_exl3.K != H * D || hc->down_exl3.N != rank ||
            hc->up_exl3.K != rank || hc->up_exl3.N != H * D) return;
        hc->fn_q8_uv_off = cur_fn_uv;
        hc->fn_scale_off = cur_fn_sc;
        hc->up_q8_uv_off = cur_up_uv;
        hc->up_scale_off = cur_up_sc;
        cur_fn_uv += (rank + H) * ((H * D) / 16u);
        cur_fn_sc += rank + H;
        cur_up_uv += (H * D) * (rank / 16u);
        cur_up_sc += H * D;
    }

    std::vector<uint8_t> fn_bytes(size_t(cur_fn_uv) * 16u, 0);
    std::vector<uint8_t> up_bytes(size_t(cur_up_uv) * 16u, 0);
    std::vector<float> fn_sc(cur_fn_sc, 1.0f), up_sc(cur_up_sc, 1.0f);

    auto quant_row = [](const float* src, uint32_t k, uint8_t* dst) -> float {
        float amax = 1e-12f;
        for (uint32_t i = 0; i < k; ++i) amax = std::max(amax, std::abs(src[i]));
        float scale = amax / 127.0f;
        for (uint32_t i = 0; i < k; ++i) {
            int q = int(std::lrint(src[i] / scale));
            q = std::max(-127, std::min(127, q));
            dst[i] = uint8_t(int8_t(q));
        }
        return scale;
    };

    std::vector<uint16_t> wdown(size_t(H) * D * rank);
    std::vector<uint16_t> wup(size_t(H) * D * rank);
    std::vector<float> inj(size_t(H) * H * D);
    std::vector<float> row(H * D);

    for (HCRef* hc : sites) {
        const uint64_t dn_off = uint64_t(hc->down_exl3.weff_u32_off) * 4ull;
        const uint64_t up_off = uint64_t(hc->up_exl3.weff_u32_off) * 4ull;
        ctx_.download(*weff_w_buf_[hc->down_exl3.weff_buf], wdown.data(), wdown.size() * 2ull, dn_off);
        ctx_.download(*weff_w_buf_[hc->up_exl3.weff_buf], wup.data(), wup.size() * 2ull, up_off);
        ctx_.download(*vec_buf_, inj.data(), inj.size() * 4ull, uint64_t(hc->inject_off) * 4ull);

        for (uint32_t r = 0; r < rank + H; ++r) {
            if (r < rank) {
                const uint16_t* src16 = wdown.data() + size_t(r) * H * D;
                for (uint32_t k = 0; k < H * D; ++k) row[k] = half_to_float(src16[k]);
            } else {
                const float* srcf = inj.data() + size_t(r - rank) * H * D;
                for (uint32_t k = 0; k < H * D; ++k) row[k] = srcf[k];
            }
            uint8_t* dst = fn_bytes.data() + (size_t(hc->fn_q8_uv_off) * 16u) + size_t(r) * H * D;
            fn_sc[hc->fn_scale_off + r] = quant_row(row.data(), H * D, dst);
        }
        for (uint32_t col = 0; col < H * D; ++col) {
            const uint16_t* src16 = wup.data() + size_t(col) * rank;
            for (uint32_t k = 0; k < rank; ++k) row[k] = half_to_float(src16[k]);
            uint8_t* dst = up_bytes.data() + (size_t(hc->up_q8_uv_off) * 16u) + size_t(col) * rank;
            up_sc[hc->up_scale_off + col] = quant_row(row.data(), rank, dst);
        }
        hc->q8_ready = true;
    }

    hc_fn_q8_buf_ = ctx_.create_buffer(fn_bytes.size());
    hc_fn_scale_buf_ = ctx_.create_buffer(fn_sc.size() * 4ull);
    hc_up_q8_buf_ = ctx_.create_buffer(up_bytes.size());
    hc_up_scale_buf_ = ctx_.create_buffer(up_sc.size() * 4ull);
    ctx_.upload(*hc_fn_q8_buf_, fn_bytes.data(), fn_bytes.size());
    ctx_.upload(*hc_fn_scale_buf_, fn_sc.data(), fn_sc.size() * 4ull);
    ctx_.upload(*hc_up_q8_buf_, up_bytes.data(), up_bytes.size());
    ctx_.upload(*hc_up_scale_buf_, up_sc.data(), up_sc.size() * 4ull);

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[strixwin] Built per-row int8 HC mix weights for " << sites.size() << " sites in "
              << sec << " s\n" << std::flush;
}

void Model::build_draft_q8_weights() {
    static const bool disabled = std::getenv("STRIXWIN_OLD_DRAFT_HEAD") != nullptr;
    if (disabled || draft_v_cols_ == 0u || !weff_w_buf_[lm_head_.weff_buf]) return;

    auto t0 = std::chrono::steady_clock::now();
    const uint32_t K = lm_head_.K, N = draft_v_cols_;
    std::vector<uint16_t> wh(size_t(N) * K);
    ctx_.download(*weff_w_buf_[lm_head_.weff_buf], wh.data(), uint64_t(N) * K * 2ull,
                  uint64_t(lm_head_.weff_u32_off) * 4ull);

    std::vector<uint8_t> q8(size_t(N) * K);
    std::vector<float> scales(N, 1.0f);
    std::vector<float> row(K);
    for (uint32_t n = 0; n < N; ++n) {
        const uint16_t* src = wh.data() + size_t(n) * K;
        float amax = 1e-12f;
        for (uint32_t k = 0; k < K; ++k) { row[k] = half_to_float(src[k]); amax = std::max(amax, std::abs(row[k])); }
        float sc = amax / 127.0f;
        scales[n] = sc;
        uint8_t* dst = q8.data() + size_t(n) * K;
        for (uint32_t k = 0; k < K; ++k) {
            int q = int(std::lrint(row[k] / sc));
            q = std::max(-127, std::min(127, q));
            dst[k] = uint8_t(int8_t(q));
        }
    }

    draft_q8_buf_ = ctx_.create_buffer(q8.size());
    draft_q8_scale_buf_ = ctx_.create_buffer(scales.size() * 4ull);
    ctx_.upload(*draft_q8_buf_, q8.data(), q8.size());
    ctx_.upload(*draft_q8_scale_buf_, scales.data(), scales.size() * 4ull);
    draft_q8_cols_ = N;
    draft_q8_ready_ = true;

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[strixwin] Built per-row int8 draft head (" << N << " rows) in " << sec << " s\n" << std::flush;
}

void Model::hc_mix(const HCRef& hc, uint32_t M) {
    prof_section(hc.is_exl3 ? "hc_mix_exl3" : "hc_mix_dense", [&]() {
    const uint32_t D = uint32_t(cfg.hidden_size), H = uint32_t(cfg.hc_mult);
    bool fused_norm = false;
    static const bool fuse_apply_norm = std::getenv("STRIXWIN_OLD_HC_APPLY_NORM") == nullptr;
    if (hc_pending_) {
        if (fuse_apply_norm && hc_pending_M_ == M && D == 2048u) {
            P16 ap{};
            ap.u[0] = M; ap.u[1] = D; ap.u[2] = H; ap.u[4] = hc_pending_sub_off_;
            ap.u[6] = D; ap.u[7] = hc.norm_w_off; ap.u[9] = f_to_u(cfg.rms_norm_eps);
            ctx_.record_dispatch("gr_apply_norm", ap.u, sizeof(ap.u), M, H, 1,
                                 {{streams_buf_.get(), 0}, {hc_pending_sub_out_, 0}, {gr_post_buf_.get(), 0},
                                  {vec_buf_.get(), 0}, {gr_normed_buf_.get(), 0}});
            hc_pending_ = false;
            hc_pending_sub_out_ = nullptr;
            fused_norm = true;
        } else {
            flush_hc_pending();
        }
    }
    P16 gn{};
    gn.u[0] = D; gn.u[1] = H; gn.u[2] = M; gn.u[3] = 0; gn.u[4] = hc.norm_w_off; gn.u[5] = 0;
    gn.u[6] = H * D; gn.u[7] = H * D; gn.u[8] = 1; gn.u[9] = f_to_u(cfg.rms_norm_eps);
    if (!fused_norm)
        ctx_.record_dispatch("gr_norm", gn.u, sizeof(gn.u), M, H, 1,
                             {{streams_buf_.get(), 0}, {vec_buf_.get(), 0}, {gr_normed_buf_.get(), 0}});

    static const bool old_hc_mix = std::getenv("STRIXWIN_OLD_HC_MIX") != nullptr;
    if (hc.q8_ready && !old_hc_mix && M <= 4u) {
        P16 fn{};
        fn.u[0] = H * D; fn.u[1] = uint32_t(cfg.hc_rank); fn.u[2] = H;
        fn.u[3] = hc.fn_q8_uv_off; fn.u[4] = hc.fn_scale_off;
        ctx_.record_dispatch("gr_fn_q8", fn.u, sizeof(fn.u), (uint32_t(cfg.hc_rank) + H + 3u) / 4u, M, 1,
                             {{gr_normed_buf_.get(), 0}, {hc_fn_q8_buf_.get(), 0}, {hc_fn_scale_buf_.get(), 0},
                              {dm_buf_.get(), 0}, {gr_post_buf_.get(), 0}});
        P16 up{};
        up.u[0] = D; up.u[1] = H; up.u[2] = uint32_t(cfg.hc_rank);
        up.u[3] = hc.up_q8_uv_off; up.u[4] = hc.up_scale_off;
        ctx_.record_dispatch("gr_up_q8_gate", up.u, sizeof(up.u), (D + 3u) / 4u, M, 1,
                             {{dm_buf_.get(), 0}, {hc_up_q8_buf_.get(), 0}, {hc_up_scale_buf_.get(), 0},
                              {gr_normed_buf_.get(), 0}, {gr_mixed_buf_.get(), 0}});
        return;
    }

    prof_section("hc_down", [&]() {
    if (hc.is_exl3)
        exl3_linear(hc.down_exl3, gr_normed_buf_.get(), 0, H * D, dm_buf_.get(), 0, uint32_t(cfg.hc_rank), M);
    else
        dense_linear(hc.down_dense, gr_normed_buf_.get(), 0, H * D, dm_buf_.get(), 0, uint32_t(cfg.hc_rank), M);
    });

    P16 av{};
    av.u[0] = M * uint32_t(cfg.hc_rank); av.u[1] = 0; av.u[2] = 0; av.u[3] = 0; av.u[4] = 0; av.u[5] = f_to_u(float(H));
    ctx_.record_dispatch("act_vec", av.u, sizeof(av.u), (av.u[0] + 255u) / 256u, 1, 1,
                         {{dm_buf_.get(), 0}, {t_buf_.get(), 0}});

    prof_section("hc_up", [&]() {
    if (hc.is_exl3)
        exl3_linear(hc.up_exl3, t_buf_.get(), 0, uint32_t(cfg.hc_rank), wpre_buf_.get(), 0, H * D, M);
    else
        dense_linear(hc.up_dense, t_buf_.get(), 0, uint32_t(cfg.hc_rank), wpre_buf_.get(), 0, H * D, M);
    });

    if (hc.has_combine != 0u) {
        P16 tp{};
        tp.u[0] = M; tp.u[1] = D; tp.u[2] = H;
        tp.u[3] = 0; tp.u[4] = hc.inject_off; tp.u[5] = 0;
        tp.u[6] = 0; tp.u[7] = 0; tp.u[8] = 0;
        ctx_.record_dispatch("gr_tail_post", tp.u, sizeof(tp.u), (D + 255u) / 256u + 1u, M, 1,
                             {{gr_normed_buf_.get(), 0}, {wpre_buf_.get(), 0}, {vec_buf_.get(), 0},
                              {gr_mixed_buf_.get(), 0}, {gr_post_buf_.get(), 0}, {gr_normed_buf_.get(), 0}});
    } else {
        P16 tail{};
        tail.u[0] = M; tail.u[1] = D; tail.u[2] = H; tail.u[3] = 0;
        tail.u[4] = 0; tail.u[5] = 0; tail.u[6] = 0; tail.u[7] = 0; tail.u[8] = 0;
        ctx_.record_dispatch("gr_tail", tail.u, sizeof(tail.u), (D + 63u) / 64u, M, 1,
                             {{gr_normed_buf_.get(), 0}, {wpre_buf_.get(), 0}, {vec_buf_.get(), 0},
                              {gr_mixed_buf_.get(), 0}, {gr_post_buf_.get(), 0}});
    }
    });
}

void Model::hc_apply(const HCRef& hc, const GpuBuffer* sub_out, uint32_t sub_off, uint32_t M) {
    (void)hc;
    static const bool fuse_apply_norm = std::getenv("STRIXWIN_OLD_HC_APPLY_NORM") == nullptr;
    if (hc_pending_) flush_hc_pending();
    if (fuse_apply_norm && M <= 4u && cfg.hidden_size == 2048) {
        hc_pending_ = true;
        hc_pending_sub_out_ = sub_out;
        hc_pending_sub_off_ = sub_off;
        hc_pending_M_ = M;
        return;
    }
    P16 p{};
    p.u[0] = M; p.u[1] = uint32_t(cfg.hidden_size); p.u[2] = uint32_t(cfg.hc_mult);
    p.u[3] = 0; p.u[4] = sub_off; p.u[5] = 0; p.u[6] = uint32_t(cfg.hidden_size);
    uint32_t hdim = uint32_t(cfg.hidden_size) * uint32_t(cfg.hc_mult);
    ctx_.record_dispatch("gr_apply", p.u, sizeof(p.u), (hdim + 127u) / 128u, M, 1,
                         {{streams_buf_.get(), 0}, {sub_out, 0}, {gr_post_buf_.get(), 0}});
}

void Model::flush_hc_pending() {
    if (!hc_pending_) return;
    uint32_t M = hc_pending_M_, D = uint32_t(cfg.hidden_size), H = uint32_t(cfg.hc_mult);
    P16 p{};
    p.u[0] = M; p.u[1] = D; p.u[2] = H;
    p.u[4] = hc_pending_sub_off_; p.u[6] = D;
    ctx_.record_dispatch("gr_apply", p.u, sizeof(p.u), (H * D + 127u) / 128u, M, 1,
                         {{streams_buf_.get(), 0}, {hc_pending_sub_out_, 0}, {gr_post_buf_.get(), 0}});
    hc_pending_ = false;
    hc_pending_sub_out_ = nullptr;
}

void Model::forward_gdn(const BlockWeights& w, uint32_t gdn_slot, uint32_t M) {
    const uint32_t D = uint32_t(cfg.hidden_size);
    prof_section("gdn_proj_qkv_z_ab", [&]() {
    const bool barrier_after = std::getenv("STRIXWIN_OLD_BATCH") != nullptr;
    static const bool old_pair = std::getenv("STRIXWIN_OLD_PAIR") != nullptr;
    static const bool old_dense = std::getenv("STRIXWIN_OLD_DENSE") != nullptr;
    if (!exl3_linear_pair(w.gdn_qkv, w.gdn_z, gr_mixed_buf_.get(), 0, D,
                          qkv_buf_.get(), 0, 8192, z_buf_.get(), 0, 4096, M, barrier_after)) {
        exl3_linear(w.gdn_qkv, gr_mixed_buf_.get(), 0, D, qkv_buf_.get(), 0, 8192, M, barrier_after);
        exl3_linear(w.gdn_z, gr_mixed_buf_.get(), 0, D, z_buf_.get(), 0, 4096, M, barrier_after);
    }
    if (!old_pair && !old_dense && w.gdn_a.K == w.gdn_b.K && w.gdn_a.N == w.gdn_b.N) {
        P16 dp{};
        dp.u[0] = M; dp.u[1] = w.gdn_b.K; dp.u[2] = w.gdn_b.N; dp.u[3] = 0; dp.u[4] = w.gdn_b.w_off;
        dp.u[5] = 0; dp.u[6] = D; dp.u[7] = w.gdn_b.N; dp.u[8] = w.gdn_b.N;
        dp.u[9] = w.gdn_a.w_off; dp.u[10] = 0; dp.u[11] = w.gdn_a.N;
        const char* pipe = M <= 16u ? "dense_wg_pair" : "dense_small_pair";
        ctx_.record_dispatch(pipe, dp.u, sizeof(dp.u), M <= 16u ? w.gdn_b.N : (w.gdn_b.N + 127u) / 128u, M, 1,
                             {{gr_mixed_buf_.get(), 0}, {dense_w_buf_.get(), 0}, {dense_w_buf_.get(), 0},
                              {b_in_buf_.get(), 0}, {a_in_buf_.get(), 0}});
    } else {
        dense_linear(w.gdn_b, gr_mixed_buf_.get(), 0, D, b_in_buf_.get(), 0, uint32_t(cfg.linear_num_value_heads), M);
        dense_linear(w.gdn_a, gr_mixed_buf_.get(), 0, D, a_in_buf_.get(), 0, uint32_t(cfg.linear_num_value_heads), M);
    }

    });
    prof_section("gdn_ba_conv_recur_norm", [&]() {
    P16 ba{};
    uint32_t nv = uint32_t(cfg.linear_num_value_heads);
    ba.u[0] = M; ba.u[1] = nv; ba.u[2] = 0; ba.u[3] = 0; ba.u[4] = w.dt_bias_off; ba.u[5] = w.a_log_off;
    ba.u[6] = 0; ba.u[7] = M * nv; ba.u[8] = f_to_u(1.0f);
    ctx_.record_dispatch("gdn_ba", ba.u, sizeof(ba.u), M, 1, 1,
                         {{b_in_buf_.get(), 0}, {a_in_buf_.get(), 0}, {vec_buf_.get(), 0},
                          {vec_buf_.get(), 0}, {ba_out_buf_.get(), 0}});

    static const bool old_gdn = std::getenv("STRIXWIN_OLD_GDN") != nullptr;
    static const bool fuse_gdn_conv_env = std::getenv("STRIXWIN_OLD_GDN_CONV") == nullptr;
    bool fuse_gdn_conv = fuse_gdn_conv_env && !old_gdn && !save_hist_states_ && M <= 4u &&
                         cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128;
    P16 cv{};
    cv.u[0] = 8192; cv.u[1] = M; cv.u[2] = 0; cv.u[3] = w.conv_w_off; cv.u[4] = 0;
    cv.u[5] = save_hist_states_ ? 1u : 0u;
    uint32_t conv_f = 8192u * uint32_t(cfg.linear_conv_kernel - 1);
    uint64_t conv_boff = save_hist_states_ ? uint64_t(gdn_slot) * 16ull * conv_f * 4ull : 0ull;
    const GpuBuffer* conv_hist_b = (save_hist_states_ && gdn_hist_conv_slab_) ? gdn_hist_conv_slab_.get() : dummy_buf_.get();
    if (!fuse_gdn_conv) {
        ctx_.record_dispatch("gdn_conv", cv.u, sizeof(cv.u), (8192 + 63u) / 64u, 1, 1,
                             {{qkv_buf_.get(), 0}, {vec_buf_.get(), 0}, {gdn_states_[gdn_slot].conv_state.get(), 0},
                              {conv_hist_b, conv_boff}});
    }

    P16 rr{};
    rr.u[0] = M; rr.u[1] = uint32_t(cfg.linear_num_key_heads); rr.u[2] = nv;
    rr.u[3] = uint32_t(cfg.linear_key_head_dim); rr.u[4] = uint32_t(cfg.linear_value_head_dim);
    rr.u[5] = 0; rr.u[6] = 0; rr.u[7] = M * nv; rr.u[8] = 0; rr.u[9] = 0; rr.u[10] = 8192;
    rr.u[11] = save_hist_states_ ? 1u : 0u;
    rr.u[12] = w.conv_w_off;
    rr.u[13] = 0;
    uint32_t rec_f = uint32_t(cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim);
    uint64_t rec_boff = save_hist_states_ ? uint64_t(gdn_slot) * 16ull * rec_f * 4ull : 0ull;
    const GpuBuffer* rec_hist_b = (save_hist_states_ && gdn_hist_recur_slab_) ? gdn_hist_recur_slab_.get() : dummy_buf_.get();
    static const bool old_gdn_chunk = std::getenv("STRIXWIN_OLD_GDN_CHUNK") != nullptr;
    bool use_gdn_chunk = !old_gdn && !old_gdn_chunk && M >= 16u && !save_hist_states_ &&
                         cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128;
    if (use_gdn_chunk) {
        ctx_.record_dispatch("gdn_chunk", rr.u, sizeof(rr.u), nv, 1, 1,
                             {{qkv_buf_.get(), 0}, {ba_out_buf_.get(), 0}, {ba_out_buf_.get(), 0},
                              {gdn_states_[gdn_slot].recur_state.get(), 0}, {gdn_core_buf_.get(), 0},
                              {rec_hist_b, rec_boff}});
    } else if (fuse_gdn_conv) {
        ctx_.record_dispatch("gdn_recur_reg_conv", rr.u, sizeof(rr.u), nv, 1, 1,
                             {{qkv_buf_.get(), 0}, {ba_out_buf_.get(), 0}, {ba_out_buf_.get(), 0},
                              {gdn_states_[gdn_slot].recur_state.get(), 0}, {gdn_core_buf_.get(), 0},
                              {rec_hist_b, rec_boff}, {vec_buf_.get(), 0},
                              {gdn_states_[gdn_slot].conv_state.get(), 0}});
    } else {
        ctx_.record_dispatch(old_gdn ? "gdn_recur" : "gdn_recur_reg", rr.u, sizeof(rr.u), nv, 1, 1,
                             {{qkv_buf_.get(), 0}, {ba_out_buf_.get(), 0}, {ba_out_buf_.get(), 0},
                              {gdn_states_[gdn_slot].recur_state.get(), 0}, {gdn_core_buf_.get(), 0},
                              {rec_hist_b, rec_boff}});
    }

    P16 ng{};
    ng.u[0] = nv; ng.u[1] = uint32_t(cfg.linear_value_head_dim); ng.u[2] = M;
    ng.u[3] = 0; ng.u[4] = w.gdn_norm_w_off; ng.u[5] = 0; ng.u[6] = 0; ng.u[7] = f_to_u(cfg.rms_norm_eps);
    ctx_.record_dispatch("gdn_norm_gate", ng.u, sizeof(ng.u), M, nv, 1,
                         {{gdn_core_buf_.get(), 0}, {vec_buf_.get(), 0}, {z_buf_.get(), 0}, {gdn_normed_buf_.get(), 0}});

    });
    prof_section("gdn_out_proj", [&]() {
    exl3_linear(w.gdn_out, gdn_normed_buf_.get(), 0, uint32_t(cfg.linear_num_value_heads * cfg.linear_value_head_dim),
                sub_out_buf_.get(), 0, D, M);
    });
}

void Model::forward_attn(const BlockWeights& w, uint32_t attn_slot, uint32_t M) {
    const uint32_t D = uint32_t(cfg.hidden_size);
    AttnState& st = attn_states_[attn_slot];
    static const bool old_pf_attn = std::getenv("STRIXWIN_OLD_PF_ATTN") != nullptr;
    static const bool old_qsa_gqa = std::getenv("STRIXWIN_OLD_QSA_GQA") != nullptr;
    static const bool old_qsa_rescale = std::getenv("STRIXWIN_OLD_QSA_RESCALE") != nullptr;
    uint32_t past_len = chunk_past_len_;
    uint32_t total_len = past_len + M;

    prof_section("attn_proj", [&]() {
    const bool barrier_after = std::getenv("STRIXWIN_OLD_BATCH") != nullptr;
    if (!exl3_linear_pair(w.q_proj, w.idx_qk_proj, gr_mixed_buf_.get(), 0, D,
                          qg_buf_.get(), 0, w.q_proj.N, idx_qk_buf_.get(), 0, w.idx_qk_proj.N, M, barrier_after)) {
        exl3_linear(w.q_proj, gr_mixed_buf_.get(), 0, D, qg_buf_.get(), 0, w.q_proj.N, M, barrier_after);
        exl3_linear(w.idx_qk_proj, gr_mixed_buf_.get(), 0, D, idx_qk_buf_.get(), 0, w.idx_qk_proj.N, M, barrier_after);
    }
    if (!exl3_linear_pair(w.k_proj, w.v_proj, gr_mixed_buf_.get(), 0, D,
                          k_in_buf_.get(), 0, w.k_proj.N, v_in_buf_.get(), 0, w.v_proj.N, M, barrier_after)) {
        exl3_linear(w.k_proj, gr_mixed_buf_.get(), 0, D, k_in_buf_.get(), 0, w.k_proj.N, M, barrier_after);
        exl3_linear(w.v_proj, gr_mixed_buf_.get(), 0, D, v_in_buf_.get(), 0, w.v_proj.N, M, barrier_after);
    }
    if (!barrier_after) ctx_.memory_barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    });
    prof_section("attn_prep_qsa", [&]() {
    P16 qp{};
    qp.u[0] = uint32_t(cfg.num_q_heads); qp.u[1] = uint32_t(cfg.num_kv_heads); qp.u[2] = uint32_t(cfg.head_dim);
    qp.u[3] = M; qp.u[4] = past_len;
    qp.u[5] = 0; qp.u[6] = 0; qp.u[7] = 0; qp.u[8] = w.q_norm_w_off; qp.u[9] = w.k_norm_w_off;
    qp.u[10] = 0; qp.u[11] = 0; qp.u[12] = 0; qp.u[13] = 0;
    qp.u[14] = f_to_u(cfg.rms_norm_eps); qp.u[15] = f_to_u(cfg.rope_theta);
    ctx_.record_dispatch("attn_qk_prep", qp.u, sizeof(qp.u), M, uint32_t(cfg.num_q_heads + cfg.num_kv_heads), 1,
                         {{qg_buf_.get(), 0}, {k_in_buf_.get(), 0}, {v_in_buf_.get(), 0},
                          {vec_buf_.get(), 0}, {vec_buf_.get(), 0}, {q_out_buf_.get(), 0},
                          {attn_gate_buf_.get(), 0}, {st.k_cache.get(), 0}, {st.v_cache.get(), 0}});

    static const bool old_qsa = std::getenv("STRIXWIN_OLD_QSA") != nullptr;
    const bool make_h16 = st.k_cache_h && !old_qsa && !old_pf_attn && !old_qsa_gqa && M >= 9u &&
                          cfg.head_dim == 256u && cfg.indexer_compress_ratio == 4u &&
                          uint32_t(cfg.num_q_heads) == 8u * uint32_t(cfg.num_kv_heads);
    if (make_h16) {
        convert_kv_h16_range(st, st.kv_h16_done, past_len + M);
    }

    P16 ip{};
    ip.u[0] = M; ip.u[1] = past_len; ip.u[2] = 0; ip.u[3] = w.idx_q_ln_w_off; ip.u[4] = 0;
    ip.u[5] = 0; ip.u[6] = f_to_u(cfg.rms_norm_eps); ip.u[7] = f_to_u(cfg.rope_theta);
    ip.u[8] = uint32_t(cfg.indexer_head_dim);
    ctx_.record_dispatch("qsa_index_prep", ip.u, sizeof(ip.u), M, 5, 1,
                         {{idx_qk_buf_.get(), 0}, {vec_buf_.get(), 0}, {st.idx_raw_k.get(), 0}, {idx_q_buf_.get(), 0}});

    uint32_t cr = uint32_t(cfg.indexer_compress_ratio);
    uint32_t nb_complete = total_len / cr;
    if (nb_complete > st.pooled_done) {
        uint32_t num_new = nb_complete - st.pooled_done;
        P16 pl{};
        pl.u[0] = num_new; pl.u[1] = st.pooled_done; pl.u[2] = 0; pl.u[3] = w.idx_k_ln_w_off; pl.u[4] = 0;
        pl.u[5] = f_to_u(cfg.rms_norm_eps); pl.u[6] = f_to_u(cfg.rope_theta);
        ctx_.record_dispatch("qsa_pool", pl.u, sizeof(pl.u), num_new, 1, 1,
                             {{st.idx_raw_k.get(), 0}, {vec_buf_.get(), 0}, {st.pooled_keys.get(), 0}});
        st.pooled_done = nb_complete;
    }

    uint32_t max_blocks = uint32_t(max_ctx_) / cr + 2u;
    uint32_t mask_words = (max_blocks + 31u) / 32u;
    static const int prefill_budget_env = std::getenv("STRIXWIN_QSA_PREFILL_BUDGET")
        ? std::atoi(std::getenv("STRIXWIN_QSA_PREFILL_BUDGET")) : 0;
    uint32_t block_topk = uint32_t(cfg.indexer_budget) / cr;
    if (M >= 9u && prefill_budget_env > 0)
        block_topk = std::clamp(uint32_t(prefill_budget_env) / cr, 1u, block_topk);
    bool qsa_fast_cfg = !old_qsa && cfg.indexer_compress_ratio == 4 && cfg.indexer_n_heads == 4 && cfg.indexer_head_dim == 128;
    bool fast_qsa = qsa_fast_cfg && nb_complete <= 8192u;
    static const bool old_qsa_long = std::getenv("STRIXWIN_OLD_QSA_LONG") != nullptr;
    static const bool old_qsa_early_hist = std::getenv("STRIXWIN_OLD_QSA_EARLY_HIST") != nullptr;
    bool early_hist = M >= 64u && nb_complete > 512u && !old_qsa_early_hist;
    bool long_qsa = qsa_fast_cfg && (nb_complete > 8192u || early_hist) && !old_qsa_long;
    static const bool qsa_share4_env = std::getenv("STRIXWIN_QSA_SHARE4") != nullptr;
    static const bool old_qsa_mask_clear = std::getenv("STRIXWIN_OLD_QSA_MASK_CLEAR") != nullptr;
    static const bool old_qsa_tie_scan = std::getenv("STRIXWIN_OLD_QSA_TIE_SCAN") != nullptr;
    bool share4_qsa = qsa_share4_env && long_qsa && M >= 64u;
    P16 qs{};
    qs.u[0] = M; qs.u[1] = past_len; qs.u[2] = block_topk; qs.u[3] = mask_words;
    qs.u[4] = mask_words; qs.u[5] = 0; qs.u[6] = 0; qs.u[7] = max_blocks; qs.u[8] = nb_complete;
    qs.u[9] = (old_qsa_mask_clear || M < 1024u) ? 1u : 0u;
    uint32_t tie_scan_blocks = share4_qsa ? 2048u : 4096u;
    bool tie_scan_ok = long_qsa ? (M < 1024u || nb_complete >= tie_scan_blocks) : fast_qsa;
    qs.u[10] = (!old_qsa_tie_scan && tie_scan_ok) ? 1u : 0u;
    prof_section("qsa_select", [&]() {
    ctx_.record_dispatch(share4_qsa ? "qsa_select_long_share4" : (long_qsa ? "qsa_select_long" : (fast_qsa ? "qsa_select_fast" : "qsa_select")),
                         qs.u, sizeof(qs.u), share4_qsa ? (M + 3u) / 4u : M, 1, 1,
                         {{idx_q_buf_.get(), 0}, {st.pooled_keys.get(), 0},
                          {block_mask_buf_.get(), 0}, {score_scratch_buf_.get(), 0}});
    });

    P16 at{};
    at.u[0] = M; at.u[1] = uint32_t(cfg.num_q_heads); at.u[2] = uint32_t(cfg.num_kv_heads); at.u[3] = uint32_t(cfg.head_dim);
    at.u[4] = past_len; at.u[5] = 0; at.u[6] = 0; at.u[7] = 0; at.u[8] = 0; at.u[9] = 0;
    at.u[10] = 0; at.u[11] = mask_words;
    at.u[12] = 1u | ((make_h16 && !old_qsa_rescale) ? 2u : 0u);
    if (!old_qsa && !old_pf_attn && M >= 9u && cfg.head_dim == 256u && cfg.indexer_compress_ratio == 4) {
        at.u[13] = uint32_t(cfg.indexer_compress_ratio);
        if (!old_qsa_gqa && uint32_t(cfg.num_q_heads) == 8u * uint32_t(cfg.num_kv_heads)) {
            uint32_t pairs = (M + 1u) / 2u;
            at.u[15] = qsa_pf_index_stride_;
            prof_section("qsa_expand", [&]() {
            ctx_.record_dispatch("qsa_pf_expand2", at.u, sizeof(at.u), pairs, 1, 1,
                                 {{block_mask_buf_.get(), 0}, {block_mask_buf_.get(), 0}, {block_mask_buf_.get(), 0},
                                  {block_mask_buf_.get(), 0}, {block_mask_buf_.get(), 0}, {block_mask_buf_.get(), 0},
                                  {qsa_pf_count_buf_.get(), 0}, {qsa_pf_indices_buf_.get(), 0}, {qsa_pf_valid_buf_.get(), 0}});
            });
            prof_section("qsa_attention", [&]() {
            ctx_.record_dispatch(make_h16 ? "attn_qsa_gqa2_h16_pf" : "attn_qsa_gqa2_pf", at.u, sizeof(at.u), pairs, uint32_t(cfg.num_kv_heads), 1,
                                 {{q_out_buf_.get(), 0}, {attn_gate_buf_.get(), 0}, {make_h16 ? st.k_cache_h.get() : st.k_cache.get(), 0},
                                  {make_h16 ? st.v_cache_h.get() : st.v_cache.get(), 0}, {attn_o_buf_.get(), 0}, {block_mask_buf_.get(), 0},
                                  {qsa_pf_count_buf_.get(), 0}, {qsa_pf_indices_buf_.get(), 0}, {qsa_pf_valid_buf_.get(), 0},
                                  {dummy_buf_.get(), 0}, {dummy_buf_.get(), 0}});
            });
        } else {
            ctx_.record_dispatch("attn_qsa_pf", at.u, sizeof(at.u), (M + 15u) / 16u, uint32_t(cfg.num_q_heads), 1,
                                 {{q_out_buf_.get(), 0}, {attn_gate_buf_.get(), 0}, {st.k_cache.get(), 0},
                                  {st.v_cache.get(), 0}, {attn_o_buf_.get(), 0}, {block_mask_buf_.get(), 0}});
        }
    } else if (!old_qsa && cfg.head_dim == 256 && M <= 8u && cfg.num_q_heads <= 32u) {
        at.u[13] = 272u; at.u[14] = 4u;
        ctx_.record_dispatch("attn_qsa_fast", at.u, sizeof(at.u), M, uint32_t(cfg.num_q_heads), 4u,
                             {{q_out_buf_.get(), 0}, {attn_gate_buf_.get(), 0}, {st.k_cache.get(), 0},
                              {st.v_cache.get(), 0}, {attn_o_buf_.get(), 0}, {block_mask_buf_.get(), 0},
                              {qsa_part_buf_.get(), 0}});
        ctx_.record_dispatch("attn_qsa_merge", at.u, sizeof(at.u), M, uint32_t(cfg.num_q_heads), 1,
                             {{qsa_part_buf_.get(), 0}, {attn_gate_buf_.get(), 0}, {attn_o_buf_.get(), 0}});
    } else {
        ctx_.record_dispatch("attn_qsa", at.u, sizeof(at.u), M, uint32_t(cfg.num_q_heads), 1,
                             {{q_out_buf_.get(), 0}, {attn_gate_buf_.get(), 0}, {st.k_cache.get(), 0},
                              {st.v_cache.get(), 0}, {attn_o_buf_.get(), 0}, {block_mask_buf_.get(), 0}});
    }

    });
    prof_section("attn_o_proj", [&]() {
    exl3_linear(w.o_proj, attn_o_buf_.get(), 0, w.o_proj.K, sub_out_buf_.get(), 0, D, M);
    });
}

void Model::forward_moe(const BlockWeights& w, uint32_t block_idx, uint32_t M) {
    const uint32_t D = uint32_t(cfg.hidden_size);
    const uint32_t top_k = uint32_t(cfg.num_experts_per_tok);
    const uint32_t R = M * top_k;
    const uint32_t inter = uint32_t(cfg.moe_intermediate_size);
    const MoELayerTables& mt = moe_tables_[block_idx];

    prof_section("moe_router", [&]() {
    dense_linear(w.router_gate, gr_mixed_buf_.get(), 0, D, router_logits_buf_.get(), 0, uint32_t(cfg.num_experts), M);
    P16 rt{};
    rt.u[0] = M; rt.u[1] = uint32_t(cfg.num_experts); rt.u[2] = top_k;
    rt.u[3] = 0; rt.u[4] = 0; rt.u[5] = 0;
    ctx_.record_dispatch("moe_topk", rt.u, sizeof(rt.u), M, 1, 1,
                         {{router_logits_buf_.get(), 0}, {router_sel_buf_.get(), 0}, {router_w_buf_.get(), 0}});
    });
    prof_section("moe_shared", [&]() {
    // Shared expert (gate+up+silu fused into 3 dispatches when eligible)
    static const bool old_pair = std::getenv("STRIXWIN_OLD_PAIR") != nullptr;
    static const bool ne_fp16_env = std::getenv("STRIXWIN_NE_FP16") != nullptr;
    const Exl3Ref& sg = w.sh_gate;
    const Exl3Ref& su = w.sh_up;
    bool pair_ok = !old_pair && !ne_fp16_env && M <= 4u &&
                   sg.K == su.K && sg.N == su.N && sg.K % 128u == 0u && sg.N % 16u == 0u &&
                   (sg.bits == 3u || sg.bits == 4u || sg.bits == 6u) && sg.bits == su.bits && sg.cb == 1u;
    if (pair_ok) {
        uint32_t kt_count = sg.K / 16u;
        uint32_t ks = std::min(16u, std::max(4u, kt_count / 8u));
        ks = std::min(ks, std::max(1u, kt_count));
        P16 hp{};
        hp.u[0] = sg.K; hp.u[1] = M; hp.u[2] = 0; hp.u[3] = sg.suh_off; hp.u[4] = 0;
        hp.u[5] = D; hp.u[6] = sg.K; hp.u[8] = su.suh_off;
        ctx_.record_dispatch("had_in_pair", hp.u, sizeof(hp.u), (sg.K + 127u) / 128u, 2u * M, 1,
                             {{gr_mixed_buf_.get(), 0}, {exl3_suh_buf_.get(), 0}, {xh_pair_buf_.get(), 0}});
        P16 rp{};
        rp.u[0] = M; rp.u[1] = sg.K; rp.u[2] = sg.N; rp.u[3] = sg.bits; rp.u[4] = ks;
        rp.u[5] = sg.tr_u32; rp.u[7] = 0; rp.u[8] = su.tr_u32;
        rp.u[9] = sg.tr_nt_stride ? sg.tr_nt_stride : (sg.N / 16u); rp.u[10] = sg.K; rp.u[11] = sg.cb;
        ctx_.record_dispatch(sg.bits == 3u ? "exl3_gemv_wave_pair_b3" : sg.bits == 4u ? "exl3_gemv_wave_pair_b4" : "exl3_gemv_wave_pair_b6", rp.u, sizeof(rp.u),
                             (sg.N + 127u) / 128u, ks, 2,
                             {{exl3_trellis_buf_.get(), 0}, {xh_pair_buf_.get(), 0},
                              {part_scratch_buf_.get(), 0}, {codebook_lut_buf_.get(), 0}});
        P16 sp{};
        sp.u[0] = sg.N; sp.u[1] = M; sp.u[3] = sg.svh_off; sp.u[4] = 0; sp.u[5] = inter;
        sp.u[6] = ks; sp.u[8] = su.svh_off;
        ctx_.record_dispatch("sum_had_pair_silu", sp.u, sizeof(sp.u), (sg.N + 127u) / 128u, M, 1,
                             {{part_scratch_buf_.get(), 0}, {exl3_svh_buf_.get(), 0}, {sh_g_buf_.get(), 0}});
    } else {
        exl3_linear(sg, gr_mixed_buf_.get(), 0, D, sh_g_buf_.get(), 0, inter, M);
        exl3_linear(su, gr_mixed_buf_.get(), 0, D, sh_u_buf_.get(), 0, inter, M);
        P16 sm{};
        sm.u[0] = M * inter; sm.u[1] = 0; sm.u[2] = 0; sm.u[3] = 0;
        ctx_.record_dispatch("silu_mul", sm.u, sizeof(sm.u), (sm.u[0] + 255u) / 256u, 1, 1,
                             {{sh_g_buf_.get(), 0}, {sh_u_buf_.get(), 0}, {sh_g_buf_.get(), 0}});
    }
    exl3_linear(w.sh_down, sh_g_buf_.get(), 0, inter, sh_down_buf_.get(), 0, D, M);
    dense_linear(w.shared_gate, gr_mixed_buf_.get(), 0, D, sh_logit_buf_.get(), 0, 1, M);

    });
    prof_section("moe_routed_gu", [&]() {
    const bool old_wmma_moe = std::getenv("STRIXWIN_OLD_MOE_WMMA") != nullptr;
    const uint32_t E_exp = uint32_t(cfg.num_experts);
    if (!old_wmma_moe && M >= 16u && mt.cb == 1u && mt.gate_bits_u == mt.up_bits_u &&
        (mt.gate_bits_u == 3u || mt.gate_bits_u == 4u || mt.gate_bits_u == 6u) &&
        (mt.dn_bits_u == 3u || mt.dn_bits_u == 4u || mt.dn_bits_u == 6u) &&
        E_exp <= 256u && D % 128u == 0u && inter % 128u == 0u && top_k <= 8u) {
        const uint32_t MT = 128u;
        uint32_t max_groups = R / MT + E_exp + 2u;
        prof_section("moe_wm_group_build", [&]() {
        P16 gb{}; gb.u[0] = R; gb.u[1] = E_exp; gb.u[2] = MT;
        ctx_.record_dispatch("moe_wm_group_build", gb.u, sizeof(gb.u), 1, 1, 1,
                             {{router_sel_buf_.get(), 0}, {moe_wgdesc_buf_.get(), 0}, {moe_ord_buf_.get(), 0}, {moe_inv_buf_.get(), 0}});
        });
        prof_section("moe_pf_gather_had", [&]() {
        P16 gh{}; gh.u[0] = R; gh.u[1] = D; gh.u[3] = mt.gate_suh_off; gh.u[5] = D; gh.u[6] = top_k; gh.u[8] = mt.up_suh_off;
        uint32_t gj = R * (D / 128u);
        ctx_.record_dispatch("moe_pf_gather_had", gh.u, sizeof(gh.u), (gj + 7u) / 8u, 1, 1,
                             {{gr_mixed_buf_.get(), 0}, {moe_suh_buf_.get(), 0}, {moe_gu_had_buf_.get(), 0}, {moe_ord_buf_.get(), 0}, {router_sel_buf_.get(), 0}});
        });
        prof_section("moe_wm_gate_up", [&]() {
        P16 mg{}; mg.u[0] = R; mg.u[1] = D; mg.u[2] = inter; mg.u[3] = D / 8u; mg.u[4] = R * (D / 8u); mg.u[5] = R * inter; mg.u[6] = mt.cb;
        ctx_.record_dispatch(mt.gate_bits_u == 3u ? "moe_wmma5_b3" : mt.gate_bits_u == 4u ? "moe_wmma5_b4" : "moe_wmma5_b6", mg.u, sizeof(mg.u), (inter + 127u) / 128u, max_groups, 2,
                             {{mt.trellis_slab.get(), 0}, {meta_u32_buf_.get(), uint64_t(mt.gate_off_tab_off) * 4ull}, {moe_wgdesc_buf_.get(), 0},
                              {moe_gu_had_buf_.get(), 0}, {codebook_lut_buf_.get(), 0}, {moe_gu_out_h_buf_.get(), 0}, {meta_u32_buf_.get(), uint64_t(mt.up_off_tab_off) * 4ull}});
        });
        prof_section("moe_pf_act", [&]() {
        P16 ac{}; ac.u[0] = R; ac.u[1] = inter; ac.u[2] = mt.gate_svh_off; ac.u[3] = mt.up_svh_off; ac.u[4] = mt.dn_suh_off; ac.u[5] = 0;
        uint32_t aj = R * (inter / 128u);
        ctx_.record_dispatch("moe_pf_act", ac.u, sizeof(ac.u), (aj + 7u) / 8u, 1, 1,
                             {{moe_gu_out_h_buf_.get(), 0}, {moe_svh_buf_.get(), 0}, {moe_suh_buf_.get(), 0}, {moe_ord_buf_.get(), 0}, {router_sel_buf_.get(), 0}});
        });
        prof_section("moe_wm_down", [&]() {
        P16 md{}; md.u[0] = R; md.u[1] = inter; md.u[2] = D; md.u[3] = inter / 8u; md.u[4] = 0; md.u[5] = 0; md.u[6] = mt.cb;
        ctx_.record_dispatch(mt.dn_bits_u == 3u ? "moe_wmma5_b3" : mt.dn_bits_u == 4u ? "moe_wmma5_b4" : "moe_wmma5_b6", md.u, sizeof(md.u), (D + 127u) / 128u, max_groups, 1,
                             {{mt.trellis_slab.get(), 0}, {meta_u32_buf_.get(), uint64_t(mt.dn_off_tab_off) * 4ull}, {moe_wgdesc_buf_.get(), 0},
                              {moe_gu_out_h_buf_.get(), 0}, {codebook_lut_buf_.get(), 0}, {moe_down_h_buf_.get(), 0}, {meta_u32_buf_.get(), 0}});
        });
        prof_section("moe_pf_reduce_had", [&]() {
        P16 rd{}; rd.u[0] = M; rd.u[1] = D; rd.u[2] = top_k; rd.u[3] = mt.dn_svh_off; rd.u[4] = 0; rd.u[5] = 0; rd.u[6] = 0; rd.u[7] = 0; rd.u[8] = 1;
        uint32_t rj = M * (D / 128u);
        ctx_.record_dispatch("moe_pf_reduce_had", rd.u, sizeof(rd.u), (rj + 7u) / 8u, 1, 1,
                             {{moe_down_h_buf_.get(), 0}, {router_sel_buf_.get(), 0}, {router_w_buf_.get(), 0}, {moe_inv_buf_.get(), 0},
                              {moe_svh_buf_.get(), 0}, {moe_out_buf_.get(), 0}, {sh_down_buf_.get(), 0}, {sh_logit_buf_.get(), 0}});
        });
        return;
    }
    const char* ge = std::getenv("STRIXWIN_MOE_GROUPED");
    bool use_grouped = (M >= 16u) && !(ge && ge[0] == '0');
    uint32_t max_groups = R / 16u + std::min<uint32_t>(uint32_t(cfg.num_experts), R) + 8u;
    if (use_grouped) {
        P16 gb{};
        gb.u[0] = R; gb.u[1] = 16u;
        ctx_.record_dispatch("moe_group_build", gb.u, sizeof(gb.u), 1, 1, 1,
                             {{router_sel_buf_.get(), 0}, {moe_sorted_buf_.get(), 0}, {moe_gdesc_buf_.get(), 0}});
    }
    auto moe_had = [&](uint32_t K, const GpuBuffer* in_buf, uint32_t in_stride, uint32_t mode, uint32_t suh_off) {
        P16 p{};
        p.u[0] = K; p.u[1] = R; p.u[2] = 0; p.u[3] = suh_off; p.u[4] = 0;
        p.u[5] = in_stride; p.u[6] = K; p.u[7] = mode; p.u[8] = top_k;
        ctx_.record_dispatch("moe_had_in", p.u, sizeof(p.u), (K + 127u) / 128u, R, 1,
                             {{in_buf, 0}, {moe_suh_buf_.get(), 0}, {moe_xh_buf_.get(), 0}, {router_sel_buf_.get(), 0}});
    };
    auto moe_gemv = [&](uint32_t K, uint32_t N, uint32_t off_tab, uint32_t bits_tab, uint32_t svh_off,
                        const GpuBuffer* out_buf, uint32_t out_stride, uint32_t bits_u) {
        static const bool old_gemv = std::getenv("STRIXWIN_OLD_GEMV") != nullptr;
        static const bool old_moe_gemv = std::getenv("STRIXWIN_OLD_MOE_GEMV") != nullptr;
        static const uint32_t moe_ks_env = []() { const char* s = std::getenv("STRIXWIN_MOE_KS"); return s ? uint32_t(std::atoi(s)) : 0u; }();
        uint32_t ks = moe_ks_env ? moe_ks_env : ((N <= 1024u) ? 8u : 4u);
        if (old_gemv) ks = (N <= 1024u) ? 16u : 8u;
        ks = std::min(ks, std::max(1u, K / 16u));
        uint64_t max_floats = 20ull * 1024ull * 1024ull;
        while (uint64_t(ks) * R * N > max_floats && ks > 1u) ks >>= 1u;
        uint32_t ks_out = ks;

        P16 mg{};
        mg.u[0] = R; mg.u[1] = K; mg.u[2] = N; mg.u[5] = 0; mg.u[7] = ks; mg.u[10] = K;
        mg.u[11] = mt.cb;
        if (use_grouped) {
            ctx_.record_dispatch("moe_group_gemm16", mg.u, sizeof(mg.u), (N + 63u) / 64u, max_groups, ks,
                                 {{mt.trellis_slab.get(), 0},
                                  {meta_u32_buf_.get(), uint64_t(off_tab) * 4ull},
                                  {meta_u32_buf_.get(), uint64_t(bits_tab) * 4ull},
                                  {moe_xh_buf_.get(), 0}, {router_sel_buf_.get(), 0},
                                  {moe_svh_buf_.get(), 0}, {moe_part_buf_.get(), 0}, {codebook_lut_buf_.get(), 0},
                                  {moe_gdesc_buf_.get(), 0}, {moe_sorted_buf_.get(), 0}});
        } else if (!old_gemv && !old_moe_gemv && M < 16u) {
            uint32_t wks = (K <= 512u) ? 2u : 8u;
            wks = std::min(moe_ks_env ? moe_ks_env : wks, std::max(1u, K / 16u));
            while (uint64_t(wks) * R * N > max_floats && wks > 1u) wks >>= 1u;
            ks_out = wks;
            mg.u[7] = wks;
            const char* moe_pipe = bits_u == 3u ? "moe_expert_gemv_wave_b3"
                : bits_u == 4u ? "moe_expert_gemv_wave_b4"
                : bits_u == 6u ? "moe_expert_gemv_wave_b6" : "moe_expert_gemv_wave";
            ctx_.record_dispatch(moe_pipe, mg.u, sizeof(mg.u), (N + 127u) / 128u, R, wks,
                                 {{mt.trellis_slab.get(), 0},
                                  {meta_u32_buf_.get(), uint64_t(off_tab) * 4ull},
                                  {meta_u32_buf_.get(), uint64_t(bits_tab) * 4ull},
                                  {moe_xh_buf_.get(), 0}, {router_sel_buf_.get(), 0},
                                  {moe_svh_buf_.get(), 0}, {moe_part_buf_.get(), 0}, {codebook_lut_buf_.get(), 0}});
        } else {
            ctx_.record_dispatch(old_gemv ? "moe_expert_gemv_reg" : "moe_expert_gemv_fast", mg.u, sizeof(mg.u), (N + 63u) / 64u, R, ks,
                                 {{mt.trellis_slab.get(), 0},
                                  {meta_u32_buf_.get(), uint64_t(off_tab) * 4ull},
                                  {meta_u32_buf_.get(), uint64_t(bits_tab) * 4ull},
                                  {moe_xh_buf_.get(), 0}, {router_sel_buf_.get(), 0},
                                  {moe_svh_buf_.get(), 0}, {moe_part_buf_.get(), 0}, {codebook_lut_buf_.get(), 0}});
        }

        P16 so{};
        so.u[0] = R; so.u[1] = N; so.u[2] = ks_out; so.u[3] = svh_off; so.u[4] = N;
        so.u[5] = 0; so.u[6] = out_stride;
        ctx_.record_dispatch("moe_sum_had_out", so.u, sizeof(so.u), (N + 127u) / 128u, R, 1,
                             {{moe_part_buf_.get(), 0}, {router_sel_buf_.get(), 0},
                              {moe_svh_buf_.get(), 0}, {out_buf, 0}});
    };

    static const bool old_pair = std::getenv("STRIXWIN_OLD_PAIR") != nullptr;
    static const bool old_gemv_p = std::getenv("STRIXWIN_OLD_GEMV") != nullptr;
    static const bool old_moe_gemv_p = std::getenv("STRIXWIN_OLD_MOE_GEMV") != nullptr;
    static const uint32_t moe_ks_env_p = []() { const char* s = std::getenv("STRIXWIN_MOE_KS"); return s ? uint32_t(std::atoi(s)) : 0u; }();
    bool rpair_ok = !use_grouped && !old_pair && !old_gemv_p && !old_moe_gemv_p && M < 16u &&
                    mt.gate_bits_u == mt.up_bits_u &&
                    (mt.gate_bits_u == 3u || mt.gate_bits_u == 4u || mt.gate_bits_u == 6u);
    if (rpair_ok) {
        const uint32_t K = D, N = inter;
        uint32_t wks = moe_ks_env_p ? moe_ks_env_p : 8u;
        wks = std::min(wks, std::max(1u, K / 16u));
        while (uint64_t(wks) * (2u * R) * N > 20ull * 1024ull * 1024ull && wks > 1u) wks >>= 1u;
        P16 hp{};
        hp.u[0] = K; hp.u[1] = R; hp.u[2] = 0; hp.u[3] = mt.gate_suh_off; hp.u[4] = 0;
        hp.u[5] = D; hp.u[6] = K; hp.u[7] = 0; hp.u[8] = top_k; hp.u[9] = mt.up_suh_off;
        ctx_.record_dispatch("moe_had_in_gu", hp.u, sizeof(hp.u), (K + 127u) / 128u, 2u * R, 1,
                             {{gr_mixed_buf_.get(), 0}, {moe_suh_buf_.get(), 0}, {moe_xh_buf_.get(), 0}, {router_sel_buf_.get(), 0}});
        P16 mg{};
        mg.u[0] = R; mg.u[1] = K; mg.u[2] = N; mg.u[5] = 0; mg.u[7] = wks; mg.u[10] = K; mg.u[11] = mt.cb;
        ctx_.record_dispatch(mt.gate_bits_u == 3u ? "moe_expert_gemv_wave_gu_b3" : mt.gate_bits_u == 4u ? "moe_expert_gemv_wave_gu_b4" : "moe_expert_gemv_wave_gu_b6", mg.u, sizeof(mg.u),
                             (N + 127u) / 128u, 2u * R, wks,
                             {{mt.trellis_slab.get(), 0},
                              {meta_u32_buf_.get(), uint64_t(mt.gate_off_tab_off) * 4ull},
                              {meta_u32_buf_.get(), uint64_t(mt.gate_bits_tab_off) * 4ull},
                              {moe_xh_buf_.get(), 0}, {router_sel_buf_.get(), 0},
                              {moe_svh_buf_.get(), 0}, {moe_part_buf_.get(), 0}, {codebook_lut_buf_.get(), 0},
                              {meta_u32_buf_.get(), uint64_t(mt.up_off_tab_off) * 4ull}});
        P16 so{};
        so.u[0] = R; so.u[1] = N; so.u[2] = wks; so.u[3] = mt.gate_svh_off; so.u[4] = N;
        so.u[5] = 0; so.u[6] = inter; so.u[8] = mt.up_svh_off;
        ctx_.record_dispatch("moe_sum_had_gu_silu", so.u, sizeof(so.u), (N + 127u) / 128u, R, 1,
                             {{moe_part_buf_.get(), 0}, {router_sel_buf_.get(), 0}, {moe_svh_buf_.get(), 0}, {gate_out_buf_.get(), 0}});
    } else {
        moe_had(D, gr_mixed_buf_.get(), D, 0, mt.gate_suh_off);
        moe_gemv(D, inter, mt.gate_off_tab_off, mt.gate_bits_tab_off, mt.gate_svh_off, gate_out_buf_.get(), inter, mt.gate_bits_u);
        moe_had(D, gr_mixed_buf_.get(), D, 0, mt.up_suh_off);
        moe_gemv(D, inter, mt.up_off_tab_off, mt.up_bits_tab_off, mt.up_svh_off, up_out_buf_.get(), inter, mt.up_bits_u);

        P16 sm2{};
        sm2.u[0] = R * inter; sm2.u[1] = 0; sm2.u[2] = 0; sm2.u[3] = 0;
        ctx_.record_dispatch("silu_mul", sm2.u, sizeof(sm2.u), (sm2.u[0] + 255u) / 256u, 1, 1,
                             {{gate_out_buf_.get(), 0}, {up_out_buf_.get(), 0}, {gate_out_buf_.get(), 0}});
    }

    moe_had(inter, gate_out_buf_.get(), inter, 1, mt.dn_suh_off);
    moe_gemv(inter, D, mt.dn_off_tab_off, mt.dn_bits_tab_off, mt.dn_svh_off, down_out_buf_.get(), D, mt.dn_bits_u);

    P16 red{};
    red.u[0] = M; red.u[1] = D; red.u[2] = top_k; red.u[3] = 0; red.u[4] = 0; red.u[5] = 0;
    red.u[6] = 0; red.u[7] = 0; red.u[8] = 1;
    ctx_.record_dispatch("moe_reduce", red.u, sizeof(red.u), 16, M, 1,
                         {{down_out_buf_.get(), 0}, {router_w_buf_.get(), 0}, {moe_out_buf_.get(), 0},
                          {sh_down_buf_.get(), 0}, {sh_logit_buf_.get(), 0}});
    });
}

void Model::gather_ple_embeddings(uint32_t M) {
    if (!ple_ssd_ready_ || ple_host_gathered_) return;
    const size_t emb_floats = size_t(M) * uint32_t(cfg.ple_embed_dim);
    ple_host_stage_.resize(emb_floats);
    const uint8_t* base = ple_pack_mmap_->data;

#ifdef _WIN32
    if (M >= 64u) {
        std::unordered_set<uintptr_t> pages;
        pages.reserve(size_t(M) * 4u);
        std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        ranges.reserve(size_t(M) * 4u);
        for (uint32_t i = 0; i < M * 16u; ++i) {
            uint32_t row = last_ngram_rows_[size_t(i)];
            if (row >= ple_max_valid_row_) continue;
            uint32_t chunk = row / ple_chunk_rows_;
            uint32_t loc = row % ple_chunk_rows_;
            const uint8_t* src = base + ple_chunk_file_off_[chunk] + uint64_t(loc) * 256ull;
            uintptr_t page = reinterpret_cast<uintptr_t>(src) & ~uintptr_t(4095);
            if (pages.insert(page).second) {
                WIN32_MEMORY_RANGE_ENTRY e{};
                e.VirtualAddress = reinterpret_cast<PVOID>(page);
                e.NumberOfBytes = 4096;
                ranges.push_back(e);
            }
        }
        if (!ranges.empty())
            PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
    }
#endif

    auto gather_range = [&](uint32_t m0, uint32_t m1) {
        for (uint32_t m = m0; m < m1; ++m) {
            for (uint32_t h = 0; h < 16u; ++h) {
                uint32_t row = last_ngram_rows_[size_t(m) * 16u + h];
                uint32_t words[64];
                if (row < ple_max_valid_row_) {
                    uint32_t chunk = row / ple_chunk_rows_;
                    uint32_t loc = row % ple_chunk_rows_;
                    const uint8_t* src = base + ple_chunk_file_off_[chunk] + uint64_t(loc) * 256ull;
                    std::memcpy(words, src, 256);
                } else {
                    std::memset(words, 0, sizeof(words));
                }
                uint32_t* dst = reinterpret_cast<uint32_t*>(ple_host_stage_.data() + (size_t(m) * 16u + h) * 128u);
                for (uint32_t w = 0; w < 64u; ++w) {
                    dst[2u * w] = (words[w] & 0xffffu) << 16;
                    dst[2u * w + 1u] = (words[w] >> 16) << 16;
                }
            }
        }
    };

    if (M >= 256u) {
        const uint32_t nthreads = 4u;
        std::vector<std::thread> workers;
        workers.reserve(nthreads);
        for (uint32_t t = 0; t < nthreads; ++t) {
            uint32_t m0 = (M * t) / nthreads;
            uint32_t m1 = (M * (t + 1u)) / nthreads;
            workers.emplace_back(gather_range, m0, m1);
        }
        for (auto& w : workers) w.join();
    } else {
        gather_range(0, M);
    }
    ple_host_gathered_ = true;
}

void Model::forward_ple(uint32_t M) {
    const uint32_t D = uint32_t(cfg.hidden_size), H = uint32_t(cfg.hc_mult);

    if (ple_ssd_ready_) {
        gather_ple_embeddings(M);
        const size_t emb_floats = size_t(M) * uint32_t(cfg.ple_embed_dim);
        if (ple_emb_buf_->mapped)
            std::memcpy(ple_emb_buf_->mapped, ple_host_stage_.data(), emb_floats * 4ull);
        else
            ctx_.upload(*ple_emb_buf_, ple_host_stage_.data(), emb_floats * 4ull);
    } else {
        P16 pg{};
        pg.u[0] = M; pg.u[1] = ple_chunk_rows_; pg.u[3] = 0; pg.u[4] = ple_max_valid_row_;
        std::vector<BufferBinding> pb;
        for (int i = 0; i < 14; ++i) pb.push_back({ple_table_bufs_[size_t(i)].get(), 0});
        pb.push_back({ngram_ids_buf_.get(), 0});
        pb.push_back({ple_emb_buf_.get(), 0});
        ctx_.record_dispatch("ple_gather", pg.u, sizeof(pg.u), M, 16, 1, pb);
    }

    exl3_linear(ple_w_.key_proj, ple_emb_buf_.get(), 0, uint32_t(cfg.ple_embed_dim),
                ple_key_buf_.get(), 0, H * D, M);

    auto gnorm = [&](const GpuBuffer* xb, uint32_t xoff, const GpuBuffer* ob, uint32_t w_off) {
        P16 gn{};
        gn.u[0] = D; gn.u[1] = H; gn.u[2] = M; gn.u[3] = xoff; gn.u[4] = w_off; gn.u[5] = 0;
        gn.u[6] = H * D; gn.u[7] = H * D; gn.u[8] = 1; gn.u[9] = f_to_u(cfg.rms_norm_eps);
        ctx_.record_dispatch("gr_norm", gn.u, sizeof(gn.u), M, H, 1,
                             {{xb, 0}, {vec_buf_.get(), 0}, {ob, 0}});
    };
    gnorm(ple_key_buf_.get(), 0, ple_key_n_buf_.get(), ple_w_.norm_key_w_off);
    exl3_linear(ple_w_.value_proj, ple_emb_buf_.get(), 0, uint32_t(cfg.ple_embed_dim),
                ple_val_buf_.get(), 0, D, M);
    gnorm(streams_buf_.get(), 0, ple_q_n_buf_.get(), ple_w_.norm_query_w_off);

    P16 gt{};
    gt.u[0] = M; gt.u[1] = H; gt.u[2] = D; gt.u[3] = 0; gt.u[4] = 0; gt.u[5] = 0; gt.u[6] = 0;
    ctx_.record_dispatch("ple_gated", gt.u, sizeof(gt.u), M, H, 1,
                         {{ple_q_n_buf_.get(), 0}, {ple_key_n_buf_.get(), 0}, {ple_val_buf_.get(), 0}, {ple_gated_buf_.get(), 0}});

    // norm_conv uses D per group; ple_gated layout is [M][H][D] (same stride H*D)
    gnorm(ple_gated_buf_.get(), 0, ple_nc_buf_.get(), ple_w_.norm_conv_w_off);

    P16 cv{};
    cv.u[0] = H * D; cv.u[1] = M; cv.u[2] = 0; cv.u[3] = ple_w_.conv_w_off; cv.u[4] = 0;
    cv.u[5] = 0; cv.u[6] = 0; cv.u[7] = H * D;
    cv.u[8] = save_hist_states_ ? 1u : 0u;
    const GpuBuffer* ple_hist_b = (save_hist_states_ && ple_hist_slab_) ? ple_hist_slab_.get() : dummy_buf_.get();
    ctx_.record_dispatch("ple_conv", cv.u, sizeof(cv.u), (H * D + 63u) / 64u, 1, 1,
                         {{ple_nc_buf_.get(), 0}, {vec_buf_.get(), 0}, {ple_conv_state_buf_.get(), 0},
                          {ple_gated_buf_.get(), 0}, {streams_buf_.get(), 0}, {ple_hist_b, 0}});
}

void Model::compute_ngram_rows(const std::vector<int64_t>& ids_chunk, uint32_t past_len, uint32_t M,
                               std::vector<uint32_t>& rows_out) {
    (void)past_len;
    uint32_t ctx_len = uint32_t(cfg.ngram_size - 1);
    int64_t eos = int64_t(cfg.ple_eos_token_id);

    std::vector<int64_t> th_pad(size_t(ctx_len + hist_tokens_.size() + ids_chunk.size()), eos);
    for (size_t i = 0; i < hist_tokens_.size(); ++i) th_pad[size_t(ctx_len) + i] = hist_tokens_[i];
    for (size_t i = 0; i < ids_chunk.size(); ++i) th_pad[size_t(ctx_len + hist_tokens_.size()) + i] = ids_chunk[i];

    std::vector<int64_t> strict_prev(th_pad.size(), -1);
    int64_t last_eos = -1;
    for (size_t j = 0; j < th_pad.size(); ++j) {
        strict_prev[j] = last_eos;
        if (th_pad[j] == eos) last_eos = int64_t(j);
    }

    rows_out.resize(size_t(M) * 16u, 0u);
    uint64_t mult0 = uint64_t(ple_w_.multipliers[0]);
    uint64_t mult1 = uint64_t(ple_w_.multipliers[1]);
    uint64_t mult2 = uint64_t(ple_w_.multipliers[2]);

    for (uint32_t m = 0; m < M; ++m) {
        int64_t hpos = int64_t(ctx_len + hist_tokens_.size()) + int64_t(m);
        int64_t prev_eos = strict_prev[size_t(hpos)];
        int64_t pos_in_seg = hpos - (prev_eos + 1);

        int64_t shifted[3] = {0, 0, 0};
        for (int s = 0; s < 3; ++s) {
            int64_t src_pos = hpos - s;
            shifted[s] = (pos_in_seg >= s && src_pos >= 0) ? th_pad[size_t(src_pos)] : eos;
        }
        uint64_t mix01 = (uint64_t(shifted[0]) * mult0) ^ (uint64_t(shifted[1]) * mult1);
        uint64_t mix012 = mix01 ^ (uint64_t(shifted[2]) * mult2);

        for (int h = 0; h < 16; ++h) {
            int64_t mixed = (h < 8) ? int64_t(mix01) : int64_t(mix012);
            int64_t sz = ple_w_.head_vocab_sizes[size_t(h)];
            int64_t r = mixed % sz;
            if (r < 0) r += sz;
            int64_t row = r + ple_w_.head_offsets[size_t(h)];
            rows_out[size_t(m) * 16u + size_t(h)] = uint32_t(row);
        }
    }
}

void Model::forward_block(uint32_t block_idx, uint32_t M) {
    const BlockWeights& w = blocks_[block_idx];
    hc_mix(w.attn_hc, M);
    if (dflash2_ && dflash2_active_) dflash2_->capture_tap(block_idx, M);
    if (!w.is_full_attn)
        forward_gdn(w, uint32_t(gdn_slot_of_block_[block_idx]), M);
    else
        forward_attn(w, uint32_t(attn_slot_of_block_[block_idx]), M);
    hc_apply(w.attn_hc, sub_out_buf_.get(), 0, M);

    hc_mix(w.mlp_hc, M);
    forward_moe(w, block_idx, M);
    hc_apply(w.mlp_hc, moe_out_buf_.get(), 0, M);
}

void Model::run_one_chunk(const std::vector<int64_t>& ids_chunk, bool compute_logits, bool all_logits_rows,
                          bool download_logits, bool gpu_argmax) {
    uint32_t M = uint32_t(ids_chunk.size());
    if (M == 0) return;
    gpu_argmax_ready_ = false;
    if (M > uint32_t(chunk_size_)) throw std::runtime_error("Chunk larger than configured chunk_size");
    uint32_t past_len = pos_;
    if (past_len + M > uint32_t(max_ctx_))
        throw std::runtime_error("Sequence length exceeds max_ctx (" + std::to_string(max_ctx_) + ")");
    chunk_past_len_ = past_len;

    if (has_ple_) {
        std::vector<uint32_t> rows;
        compute_ngram_rows(ids_chunk, past_len, M, rows);
        if (!ple_ssd_ready_) ctx_.upload(*ngram_ids_buf_, rows.data(), rows.size() * 4);
        last_ngram_rows_ = std::move(rows);
        ple_host_gathered_ = false;
    }
    std::vector<uint32_t> tids(M);
    for (uint32_t i = 0; i < M; ++i) tids[i] = uint32_t(ids_chunk[i]);
    auto tc0 = std::chrono::steady_clock::now();
    ctx_.upload(*tok_ids_buf_, tids.data(), M * 4);
    auto tc1 = std::chrono::steady_clock::now();

    ctx_.begin_commands();
    const uint32_t D = uint32_t(cfg.hidden_size), H = uint32_t(cfg.hc_mult);
    P16 em{};
    em.u[0] = D; em.u[1] = M; em.u[2] = H; em.u[3] = 0; em.u[4] = 0; em.u[5] = 0; em.u[6] = 0;
    ctx_.record_dispatch("embed_expand", em.u, sizeof(em.u), M, 1, 1,
                         {{embed_bf16_buf_.get(), 0}, {tok_ids_buf_.get(), 0}, {streams_buf_.get(), 0}, {dummy_buf_.get(), 0}});

    uint32_t max_blk = (debug_stop_after_block >= 0) ? uint32_t(debug_stop_after_block + 1) : uint32_t(cfg.num_hidden_layers);
    if (debug_stop_after_ple && has_ple_) max_blk = ple_layer_before_block_ + 1u;
    debug_collected_streams.clear();
    double seg_gpu_ms = 0.0;
    uint32_t seg_blocks = 0;
    static const bool old_ple_overlap = std::getenv("STRIXWIN_OLD_PLE_OVERLAP") != nullptr;
    const bool overlap_ple = has_ple_ && ple_ssd_ready_ && !old_ple_overlap && M >= 256u &&
                             !debug_collect_streams && debug_stop_after_block < 0 && !debug_stop_after_ple &&
                             ple_layer_before_block_ > 0u && ple_layer_before_block_ < max_blk;
    uint32_t blk = 0;
    if (overlap_ple) {
        for (; blk < ple_layer_before_block_; ++blk) forward_block(blk, M);
        ctx_.submit();
        gather_ple_embeddings(M);
        ctx_.wait();
        seg_gpu_ms += ctx_.last_gpu_submit_ms;
        ctx_.begin_commands();
        flush_hc_pending();
        forward_ple(M);
    }
    for (; blk < max_blk; ++blk) {
        if (has_ple_ && blk == ple_layer_before_block_ && !overlap_ple) { flush_hc_pending(); forward_ple(M); if (debug_stop_after_ple) break; }
        forward_block(blk, M);
        if (debug_collect_streams) {
            flush_hc_pending();
            ctx_.submit_and_wait();
            ctx_.begin_commands();
            auto rows = all_streams_rows(M);
            debug_collected_streams.insert(debug_collected_streams.end(), rows.begin(), rows.end());
        } else if (M >= 256u && ++seg_blocks >= 4u && blk + 1u < max_blk) {
            ctx_.submit_and_wait();
            seg_gpu_ms += ctx_.last_gpu_submit_ms;
            ctx_.begin_commands();
            seg_blocks = 0;
        }
    }

    if (!compute_logits) flush_hc_pending();
    if (compute_logits) {
        hc_mix(final_mixer_, M);
        uint32_t last_off = all_logits_rows ? 0u : (M - 1u) * D;
        GpuBuffer* lbuf = all_logits_rows ? verify_logits_buf_.get() : logits_buf_.get();
        prof_section("final_mixer_and_lm_head", [&]() {
        exl3_linear(lm_head_, gr_mixed_buf_.get(), last_off, D, lbuf, 0, uint32_t(cfg.vocab_size), all_logits_rows ? M : 1u);
        });
        if (all_logits_rows && !download_logits) {
            for (uint32_t r = 0; r < M; ++r) {
                P16 am{};
                am.u[0] = uint32_t(cfg.vocab_size); am.u[1] = r * uint32_t(cfg.vocab_size); am.u[2] = r;
                ctx_.record_dispatch("argmax", am.u, sizeof(am.u), 1, 1, 1,
                                     {{verify_logits_buf_.get(), 0}, {argmax_buf_.get(), 0}});
            }
        } else if (gpu_argmax && !all_logits_rows) {
            P16 am{};
            am.u[0] = uint32_t(cfg.vocab_size); am.u[1] = 0; am.u[2] = 0;
            ctx_.record_dispatch("argmax", am.u, sizeof(am.u), 1, 1, 1,
                                 {{logits_buf_.get(), 0}, {argmax_buf_.get(), 0}});
            gpu_argmax_ready_ = true;
        }
    }
    auto tr0 = std::chrono::steady_clock::now();
    const char* tr_env2 = std::getenv("STRIXWIN_TRACE");
    bool trace_eoc = (tr_env2 && tr_env2[0] != 0);
    if (trace_eoc) ctx_.trace_mark("end_of_chunk");
    ctx_.submit_and_wait();
    ctx_.last_gpu_submit_ms += seg_gpu_ms;
    if (trace_eoc) ctx_.trace_flush_print();
    auto ts1 = std::chrono::steady_clock::now();

    pos_ += M;
    last_chunk_rows_ = M;
    hist_tokens_.insert(hist_tokens_.end(), ids_chunk.begin(), ids_chunk.end());

    if (compute_logits && download_logits) {
        last_logits_.resize(size_t(cfg.vocab_size));
        if (all_logits_rows) {
            last_chunk_all_logits_.resize(size_t(M) * size_t(cfg.vocab_size));
            ctx_.download(*verify_logits_buf_, last_chunk_all_logits_.data(), last_chunk_all_logits_.size() * 4);
            std::memcpy(last_logits_.data(),
                        last_chunk_all_logits_.data() + size_t(M - 1u) * size_t(cfg.vocab_size),
                        size_t(cfg.vocab_size) * 4);
        } else {
            ctx_.download(*logits_buf_, last_logits_.data(), size_t(cfg.vocab_size) * 4);
        }
        last_logits_ready_ = true;
    } else if (compute_logits) {
        last_logits_ready_ = false;
    }
    auto td1 = std::chrono::steady_clock::now();
    if (prof_active_) {
        std::vector<std::pair<std::string, double>> rows(prof_ms_.begin(), prof_ms_.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
        double total = 0;
        for (const auto& r : rows) total += r.second;
        std::cout << "[profile] summed section time = " << total << " ms\n";
        for (const auto& r : rows) std::cout << "  " << r.first << " : " << r.second << " ms\n" << std::flush;
        prof_active_ = false;
        prof_ms_.clear();
    }
    last_upload_s = std::chrono::duration<double>(tc1 - tc0).count();
    last_record_s = std::chrono::duration<double>(tr0 - tc1).count();
    last_submit_s = std::chrono::duration<double>(ts1 - tr0).count();
    gpu_ms_accum += ctx_.last_gpu_submit_ms;
    wall_ms_accum += std::chrono::duration<double, std::milli>(td1 - tc1).count();
    last_download_s = std::chrono::duration<double>(td1 - ts1).count();
}

void Model::forward_chunk(const std::vector<int64_t>& ids, bool compute_logits, bool download_logits, bool gpu_argmax) {
    size_t done = 0;
    while (done < ids.size()) {
        size_t n = std::min(size_t(chunk_size_), ids.size() - done);
        std::vector<int64_t> sub(ids.begin() + std::ptrdiff_t(done), ids.begin() + std::ptrdiff_t(done + n));
        bool last = (done + n == ids.size());
        run_one_chunk(sub, compute_logits && last, false, download_logits || !(compute_logits && last),
                      gpu_argmax && compute_logits && last);
        done += n;
    }
}

void Model::ensure_last_logits() {
    if (last_logits_ready_ || logits_buf_ == nullptr) return;
    last_logits_.resize(size_t(cfg.vocab_size));
    ctx_.download(*logits_buf_, last_logits_.data(), size_t(cfg.vocab_size) * 4);
    last_logits_ready_ = true;
}

int64_t Model::forward_argmax_next(const std::vector<int64_t>& ids) {
    if (profile_next_token) { profile_next_token = false; prof_active_ = true; prof_ms_.clear(); }
    forward_chunk(ids, true);
    const auto& lg = last_logits_;
    size_t best = 0;
    float bv = lg[0];
    for (size_t i = 1; i < lg.size(); ++i)
        if (lg[i] > bv) { bv = lg[i]; best = i; }
    return int64_t(best);
}

std::vector<float> Model::last_row_streams() const {
    std::vector<float> all(size_t(last_chunk_rows_) * cfg.hidden_size * cfg.hc_mult, 0.0f);
    // Const method needs non-const VkContext -> const_cast for download wrapper
    Model* self = const_cast<Model*>(this);
    self->ctx_.download(*streams_buf_, all.data(), all.size() * 4);
    uint32_t H = uint32_t(cfg.hc_mult), D = uint32_t(cfg.hidden_size);
    std::vector<float> row(H * D);
    size_t base = size_t(last_chunk_rows_ - 1u) * H * D;
    std::copy(all.begin() + std::ptrdiff_t(base), all.begin() + std::ptrdiff_t(base + H * D), row.begin());
    return row;
}

std::vector<float> Model::all_streams_rows(uint32_t rows) const {
    Model* self = const_cast<Model*>(this);
    size_t n = size_t(rows) * cfg.hc_mult * cfg.hidden_size;
    std::vector<float> out(n, 0.0f);
    self->ctx_.download(*streams_buf_, out.data(), n * 4);
    return out;
}

void Model::forward_chunk_all_logits(const std::vector<int64_t>& ids_chunk, bool download_logits) {
    if (ids_chunk.size() > 16u)
        throw std::runtime_error("forward_chunk_all_logits supports up to 16 rows per chunk");
    save_hist_states_ = true;
    try { run_one_chunk(ids_chunk, true, true, download_logits); }
    catch (...) { save_hist_states_ = false; throw; }
    save_hist_states_ = false;
}

void Model::record_logits_topk(const GpuBuffer& source, uint64_t source_byte_offset, uint32_t output_row, int k) {
    const uint32_t blocks = 40u;
    P16 tk{};
    tk.u[0] = uint32_t(cfg.vocab_size);
    tk.u[1] = uint32_t(k);
    tk.u[2] = blocks;
    tk.u[4] = output_row * blocks * uint32_t(k);
    ctx_.record_dispatch("logits_topk_blocks", tk.u, sizeof(tk.u), blocks, 1, 1,
                         {{&source, source_byte_offset}, {logits_topk_work_ids_buf_.get(), 0}, {logits_topk_work_vals_buf_.get(), 0}});
    tk.u[0] = blocks * uint32_t(k);
    tk.u[3] = output_row * blocks * uint32_t(k);
    tk.u[4] = output_row * uint32_t(k);
    ctx_.record_dispatch("logits_topk_merge", tk.u, sizeof(tk.u), 1, 1, 1,
                         {{logits_topk_work_ids_buf_.get(), 0}, {logits_topk_work_vals_buf_.get(), 0},
                          {logits_topk_ids_buf_.get(), 0}, {logits_topk_vals_buf_.get(), 0}});
}

void Model::last_logits_topk_gpu(std::vector<int>& ids, std::vector<float>& values, int k) {
    k = std::clamp(k, 1, 64);
    std::vector<uint32_t> out_ids(static_cast<size_t>(k));
    std::vector<uint32_t> out_vals(static_cast<size_t>(k));
    ctx_.begin_commands();
    record_logits_topk(*logits_buf_, 0, 0, k);
    ctx_.submit_and_wait();
    ctx_.download(*logits_topk_ids_buf_, out_ids.data(), out_ids.size() * 4);
    ctx_.download(*logits_topk_vals_buf_, out_vals.data(), out_vals.size() * 4);
    ids.resize(size_t(k)); values.resize(size_t(k));
    for (int i = 0; i < k; ++i) {
        ids[size_t(i)] = int(out_ids[size_t(i)]);
        values[size_t(i)] = u_to_f(out_vals[size_t(i)]);
    }
}

int64_t Model::last_argmax_gpu() {
    uint32_t best = 0;
    if (!gpu_argmax_ready_) {
        ctx_.begin_commands();
        P16 am{};
        am.u[0] = uint32_t(cfg.vocab_size); am.u[1] = 0; am.u[2] = 0;
        ctx_.record_dispatch("argmax", am.u, sizeof(am.u), 1, 1, 1,
                             {{logits_buf_.get(), 0}, {argmax_buf_.get(), 0}});
        ctx_.submit_and_wait();
    }
    ctx_.download(*argmax_buf_, &best, 4);
    gpu_argmax_ready_ = false;
    return int64_t(best);
}

int64_t Model::forward_chunk_argmax_gpu(const std::vector<int64_t>& ids) {
    if (ids.empty()) return last_argmax_gpu();
    size_t done = 0;
    while (done < ids.size()) {
        size_t n = std::min(size_t(chunk_size_), ids.size() - done);
        std::vector<int64_t> sub(ids.begin() + std::ptrdiff_t(done), ids.begin() + std::ptrdiff_t(done + n));
        bool last = (done + n == ids.size());
        run_one_chunk(sub, last, false, false, last);
        done += n;
    }
    uint32_t best = 0;
    ctx_.download(*argmax_buf_, &best, 4);
    return int64_t(best);
}

void Model::restore_prefix_state(uint32_t i_accepted_rows) {
    const uint32_t conv_f = 8192u * uint32_t(cfg.linear_conv_kernel - 1);
    const uint32_t rec_f = uint32_t(cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim);
    std::vector<VkContext::CopyRegion> copies;
    copies.reserve(gdn_states_.size() * 2 + 1);
    for (size_t g = 0; g < gdn_states_.size(); ++g) {
        copies.push_back({gdn_hist_conv_slab_.get(), gdn_states_[g].conv_state.get(),
                          uint64_t(conv_f) * 4ull, uint64_t(uint32_t(g) * 16u + i_accepted_rows - 1u) * conv_f * 4ull, 0});
        copies.push_back({gdn_hist_recur_slab_.get(), gdn_states_[g].recur_state.get(),
                          uint64_t(rec_f) * 4ull, uint64_t(uint32_t(g) * 16u + i_accepted_rows - 1u) * rec_f * 4ull, 0});
    }
    if (has_ple_ && ple_hist_slab_)
        copies.push_back({ple_hist_slab_.get(), ple_conv_state_buf_.get(),
                          uint64_t(8192u * 9u) * 4ull, uint64_t(i_accepted_rows - 1u) * 8192u * 9u * 4ull, 0});
    ctx_.begin_commands();
    ctx_.record_copy_batch(copies);
    ctx_.submit_and_wait();

    pos_ = round_pos_ + i_accepted_rows;
    for (size_t j = 0; j < round_pooled_done_.size() && j < attn_states_.size(); ++j)
        attn_states_[j].pooled_done = round_pooled_done_[j];
}




int64_t Model::mtp_run(const std::vector<int64_t>& tok_ids, const std::vector<float>& th_stack_flat,
                       uint32_t mtp_past_len, bool compute_draft, std::vector<float>* out_last_stack) {
    const uint32_t M = uint32_t(tok_ids.size());
    if (M == 0 || !has_mtp_) return -1;
    const uint32_t D = uint32_t(cfg.hidden_size), H = uint32_t(cfg.hc_mult);
    if (M > uint32_t(chunk_size_)) throw std::runtime_error("mtp_run M exceeds chunk_size");
    std::vector<uint32_t> tids(M);
    for (uint32_t i = 0; i < M; ++i) tids[i] = uint32_t(tok_ids[i]);
    ctx_.upload(*tok_ids_buf_, tids.data(), M * 4);
    ctx_.upload(*mtp_th_buf_, th_stack_flat.data(), size_t(M) * H * D * 4);

    ctx_.begin_commands();
    record_mtp_pass(M, mtp_past_len, compute_draft, 0);
    ctx_.submit_and_wait();

    if (out_last_stack) {
        out_last_stack->resize(size_t(H) * D);
        ctx_.download(*streams_buf_, out_last_stack->data(), size_t(H) * D * 4, uint64_t(M - 1u) * H * D * 4ull);
    }
    if (compute_draft) {
        uint32_t out_id = 0;
        ctx_.download(*argmax_buf_, &out_id, 4);
        return int64_t(out_id);
    }
    return -1;
}

void Model::record_mtp_pass(uint32_t M, uint32_t mtp_past_len, bool compute_draft, uint32_t argmax_slot,
                            const GpuBuffer* th_buf) {
    const uint32_t D = uint32_t(cfg.hidden_size), H = uint32_t(cfg.hc_mult);

    P16 em{};
    em.u[0] = D; em.u[1] = M; em.u[2] = H; em.u[3] = 0; em.u[4] = 0; em.u[5] = 1; em.u[6] = 0;
    ctx_.record_dispatch("embed_expand", em.u, sizeof(em.u), M, 1, 1,
                         {{embed_bf16_buf_.get(), 0}, {tok_ids_buf_.get(), 0}, {streams_buf_.get(), 0}, {mtp_emb_raw_buf_.get(), 0}});

    P16 gn{};
    gn.u[0] = D; gn.u[1] = H; gn.u[2] = M; gn.u[3] = 0; gn.u[4] = mtp_norm_hid_w_off_; gn.u[5] = 0;
    gn.u[6] = H * D; gn.u[7] = H * D; gn.u[8] = 1; gn.u[9] = f_to_u(cfg.rms_norm_eps);
    ctx_.record_dispatch("gr_norm", gn.u, sizeof(gn.u), M, H, 1,
                         {{th_buf ? th_buf : mtp_th_buf_.get(), 0}, {vec_buf_.get(), 0}, {mtp_normed_h_buf_.get(), 0}});

    dense_linear(mtp_fc_hid_, mtp_normed_h_buf_.get(), 0, D, mtp_h_out_buf_.get(), 0, D, M * H);

    P16 ge{};
    ge.u[0] = D; ge.u[1] = 1; ge.u[2] = M; ge.u[3] = 0; ge.u[4] = mtp_norm_emb_w_off_; ge.u[5] = 0;
    ge.u[6] = D; ge.u[7] = D; ge.u[8] = 1; ge.u[9] = f_to_u(cfg.rms_norm_eps);
    ctx_.record_dispatch("gr_norm", ge.u, sizeof(ge.u), M, 1, 1,
                         {{mtp_emb_raw_buf_.get(), 0}, {vec_buf_.get(), 0}, {mtp_emb_n_buf_.get(), 0}});

    dense_linear(mtp_fc_emb_, mtp_emb_n_buf_.get(), 0, D, mtp_emb_out_buf_.get(), 0, D, M);

    P16 mc{};
    mc.u[0] = M; mc.u[1] = D; mc.u[2] = H;
    ctx_.record_dispatch("mtp_combine", mc.u, sizeof(mc.u), M, 1, 1,
                         {{mtp_h_out_buf_.get(), 0}, {mtp_emb_out_buf_.get(), 0}, {streams_buf_.get(), 0}});

    uint32_t saved_past = chunk_past_len_;
    chunk_past_len_ = mtp_past_len;
    uint32_t mblock = uint32_t(cfg.num_hidden_layers);
    uint32_t mslot = uint32_t(attn_slot_of_block_[size_t(mblock)]);
    AttnState& st = attn_states_[mslot];
    uint32_t cr = uint32_t(cfg.indexer_compress_ratio);
    uint32_t exp_pool = mtp_past_len / cr;
    if (st.pooled_done > exp_pool) st.pooled_done = exp_pool;

    forward_block(mblock, M);
    chunk_past_len_ = saved_past;

    if (compute_draft) {
        hc_mix(mtp_mixer_, M);
        uint32_t V = uint32_t(cfg.vocab_size);
        uint32_t last_off = (M - 1u) * D;
        if (draft_v_cols_ > 0u) {
            static const bool old_draft_head = std::getenv("STRIXWIN_OLD_DRAFT_HEAD") != nullptr;
            if (draft_q8_ready_ && !old_draft_head && draft_q8_cols_ == draft_v_cols_) {
                P16 dq{};
                dq.u[0] = D; dq.u[1] = draft_q8_cols_; dq.u[5] = last_off;
                ctx_.record_dispatch("lmhead_q8_gemv", dq.u, sizeof(dq.u), (draft_q8_cols_ + 7u) / 8u, 1, 1,
                                     {{gr_mixed_buf_.get(), 0}, {draft_q8_buf_.get(), 0},
                                      {draft_q8_scale_buf_.get(), 0}, {draft_logits_buf_.get(), 0}});
            } else {
                Exl3Ref head = lm_head_;
                head.N = draft_v_cols_;
                head.tr_nt_stride = lm_head_.N / 16u;
                exl3_linear(head, gr_mixed_buf_.get(), last_off, D, draft_logits_buf_.get(), 0, V, 1u);
            }

            Exl3Ref tail = lm_head_;
            uint32_t tw = V - draft_tail_start_;
            tail.N = tw;
            tail.tr_nt_stride = lm_head_.N / 16u;
            tail.tr_u32 += (draft_tail_start_ / 16u) * (8u * lm_head_.bits);
            tail.svh_off += draft_tail_start_;
            tail.weff_u32_off = lm_head_.weff_u32_off + draft_tail_start_ * (lm_head_.K / 2u);
            exl3_linear(tail, gr_mixed_buf_.get(), last_off, D, draft_logits_buf_.get(), draft_tail_start_, V, 1u);
        } else {
            exl3_linear(lm_head_, gr_mixed_buf_.get(), last_off, D, draft_logits_buf_.get(), 0, V, 1u);
        }
        P16 am{};
        am.u[0] = V; am.u[1] = 0; am.u[2] = argmax_slot;
        ctx_.record_dispatch("argmax", am.u, sizeof(am.u), 1, 1, 1,
                             {{draft_logits_buf_.get(), 0}, {argmax_buf_.get(), 0}});
    } else {
        flush_hc_pending();
    }
}

int64_t Model::mtp_begin_greedy() {
    if (gpu_argmax_ready_) {
        mtp_pending_tok_ = last_argmax_gpu();
        return mtp_pending_tok_;
    }
    ensure_last_logits();
    const size_t V = size_t(cfg.vocab_size);
    size_t best = 0; float bv = last_logits_[0];
    for (size_t i = 1; i < V; ++i) if (last_logits_[i] > bv) { bv = last_logits_[i]; best = i; }
    mtp_pending_tok_ = int64_t(best);
    return mtp_pending_tok_;
}

int64_t Model::mtp_begin_sampled(const SamplingConfig& sample_cfg, std::mt19937_64& rng) {
    ensure_last_logits();
    mtp_pending_tok_ = sample_token(last_logits_, sample_cfg, rng);
    return mtp_pending_tok_;
}

std::vector<int64_t> Model::mtp_sampled_round(int num_draft, const SamplingConfig& sample_cfg, std::mt19937_64& rng) {
    const int draft_count = std::max(1, std::min(num_draft, 8));
    const uint32_t H = uint32_t(cfg.hc_mult), hidden = uint32_t(cfg.hidden_size), HD = H * hidden;
    if (pos_ < 1u || !has_mtp_ || mtp_pending_tok_ < 0) return {};
    const uint32_t N = pos_;
    std::vector<float> trunk_stack;
    if (!last_trunk_stacks_.empty()) {
        const size_t rows = last_trunk_stacks_.size() / HD;
        trunk_stack.assign(last_trunk_stacks_.begin() + std::ptrdiff_t((rows - 1) * HD), last_trunk_stacks_.end());
    } else {
        auto rows = all_streams_rows(last_chunk_rows_);
        trunk_stack.assign(rows.end() - std::ptrdiff_t(HD), rows.end());
    }

    round_pos_ = N;
    round_pooled_done_.clear();
    const size_t trunk_attn = size_t(attn_slot_of_block_[size_t(cfg.num_hidden_layers)]);
    for (size_t i = 0; i < trunk_attn; ++i) round_pooled_done_.push_back(attn_states_[i].pooled_done);
    if (mtp_kv_synced_pos_ < N) {
        const uint32_t start = mtp_kv_synced_pos_;
        const uint32_t count = N - start;
        if (count > uint32_t(chunk_size_)) return {};
        std::vector<int64_t> tokens(count);
        std::vector<float> stacks(size_t(count) * HD);
        const size_t rows = last_trunk_stacks_.size() / HD;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t q = start + i;
            tokens[i] = hist_tokens_[q];
            const size_t row = (q >= last_trunk_stack_base_ && q - last_trunk_stack_base_ < rows)
                ? size_t(q - last_trunk_stack_base_) : rows - 1u;
            std::memcpy(stacks.data() + size_t(i) * HD, last_trunk_stacks_.data() + row * HD, size_t(HD) * 4);
        }
        mtp_run(tokens, stacks, start, false, nullptr);
        mtp_kv_synced_pos_ = N;
    }

    std::vector<int64_t> drafts;
    std::vector<SampleDistribution> draft_distributions;
    drafts.reserve(size_t(draft_count));
    draft_distributions.reserve(size_t(draft_count));
    const size_t vocab = size_t(cfg.vocab_size);
    const int candidate_count = sample_cfg.top_k;
    std::vector<uint32_t> raw_ids(static_cast<size_t>(candidate_count)), raw_vals(static_cast<size_t>(candidate_count));
    std::vector<int> candidate_ids(static_cast<size_t>(candidate_count));
    std::vector<float> candidate_vals(static_cast<size_t>(candidate_count));
    auto download_candidates = [&](uint32_t row) {
        ctx_.download(*logits_topk_ids_buf_, raw_ids.data(), raw_ids.size() * 4, size_t(row) * candidate_count * 4);
        ctx_.download(*logits_topk_vals_buf_, raw_vals.data(), raw_vals.size() * 4, size_t(row) * candidate_count * 4);
        for (int i = 0; i < candidate_count; ++i) {
            candidate_ids[size_t(i)] = int(raw_ids[size_t(i)]);
            candidate_vals[size_t(i)] = u_to_f(raw_vals[size_t(i)]);
        }
    };
    for (int step = 0; step < draft_count; ++step) {
        const int64_t input = step == 0 ? mtp_pending_tok_ : drafts.back();
        std::vector<float> next_stack;
        mtp_run({input}, trunk_stack, N + uint32_t(step), true, &next_stack);
        trunk_stack.swap(next_stack);
        ctx_.begin_commands();
        record_logits_topk(*draft_logits_buf_, 0, 0, candidate_count);
        ctx_.submit_and_wait();
        download_candidates(0);
        draft_distributions.push_back(make_candidate_distribution(candidate_ids, candidate_vals, sample_cfg));
        drafts.push_back(sample_from_distribution(draft_distributions.back(), rng));
    }

    std::vector<int64_t> verify_inputs;
    verify_inputs.reserve(drafts.size());
    verify_inputs.push_back(mtp_pending_tok_);
    for (size_t i = 0; i + 1 < drafts.size(); ++i) verify_inputs.push_back(drafts[i]);
    forward_chunk_all_logits(verify_inputs, false);
    ctx_.begin_commands();
    for (size_t i = 0; i < drafts.size(); ++i)
        record_logits_topk(*verify_logits_buf_, i * vocab * 4, uint32_t(i), candidate_count);
    ctx_.submit_and_wait();

    std::vector<int64_t> emitted;
    size_t first_bad = drafts.size();
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (size_t i = 0; i < drafts.size(); ++i) {
        download_candidates(uint32_t(i));
        SampleDistribution target = make_candidate_distribution(candidate_ids, candidate_vals, sample_cfg);
        const double p = distribution_probability(target, int(drafts[i]));
        const double q = distribution_probability(draft_distributions[i], int(drafts[i]));
        if (q > 0.0 && uniform(rng) <= std::min(1.0, p / q)) {
            emitted.push_back(drafts[i]);
            continue;
        }
        SampleDistribution residual = residual_distribution(target, draft_distributions[i]);
        emitted.push_back(sample_from_distribution(residual, rng));
        first_bad = i;
        break;
    }

    const uint32_t committed_rows = first_bad == drafts.size() ? uint32_t(drafts.size()) : uint32_t(first_bad + 1u);
    std::vector<float> verify_stacks(size_t(committed_rows) * HD);
    ctx_.download(*streams_buf_, verify_stacks.data(), verify_stacks.size() * 4);
    if (first_bad == drafts.size()) {
        mtp_pending_tok_ = drafts.back();
    } else {
        restore_prefix_state(committed_rows);
        hist_tokens_.resize(N);
        hist_tokens_.push_back(mtp_pending_tok_);
        for (size_t i = 0; i < first_bad; ++i) hist_tokens_.push_back(drafts[i]);
        mtp_pending_tok_ = emitted.back();
        mtp_kv_synced_pos_ = std::min(mtp_kv_synced_pos_, N);
    }
    last_trunk_stacks_.swap(verify_stacks);
    last_trunk_stack_base_ = N;
    ++mtp_stats.rounds;
    mtp_stats.draft_proposed += draft_count;
    mtp_stats.draft_accepted += first_bad == drafts.size() ? draft_count : long long(first_bad);
    mtp_stats.tokens_emitted += long long(emitted.size());
    return emitted;
}

std::vector<int64_t> Model::mtp_speculative_round(int num_draft, int eos_token) {
    (void)eos_token;
    const int D = std::max(1, std::min(num_draft, 8));
    const uint32_t H = uint32_t(cfg.hc_mult), Dm = uint32_t(cfg.hidden_size), HD = H * Dm;
    if (pos_ < 1u || !has_mtp_) return {};
    const uint32_t N = pos_;  // mtp_pending_tok_ sits at index N, already emitted to user, not yet fed to trunk

    static const bool mtp_prof = std::getenv("STRIXWIN_MTP_PROF") != nullptr;
    auto now_s = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double tp0 = now_s();

    std::vector<float> th0;
    if (!last_trunk_stacks_.empty()) {
        size_t rows = last_trunk_stacks_.size() / HD;
        th0.assign(last_trunk_stacks_.begin() + std::ptrdiff_t((rows - 1) * HD), last_trunk_stacks_.end());
    } else {
        auto allr = all_streams_rows(last_chunk_rows_);
        th0.assign(allr.end() - std::ptrdiff_t(HD), allr.end());
    }

    round_pos_ = N;
    round_pooled_done_.clear();
    size_t ntrunk_attn = has_mtp_ ? size_t(attn_slot_of_block_[size_t(cfg.num_hidden_layers)]) : attn_states_.size();
    for (size_t i = 0; i < ntrunk_attn; ++i) round_pooled_done_.push_back(attn_states_[i].pooled_done);

    // Sync MTP KV cache for committed positions [mtp_kv_synced_pos_, N) (all positions < pos_ processed by trunk).
    if (mtp_kv_synced_pos_ < N) {
        uint32_t s0 = mtp_kv_synced_pos_;
        uint32_t cnt = N - s0;
        if (cnt <= uint32_t(chunk_size_)) {
            std::vector<int64_t> toks(cnt);
            std::vector<float> ths(size_t(cnt) * HD);
            size_t rows = last_trunk_stacks_.size() / HD;
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t q = s0 + i;
                toks[i] = hist_tokens_[q];
                size_t ri = (q >= last_trunk_stack_base_ && (q - last_trunk_stack_base_) < rows)
                    ? size_t(q - last_trunk_stack_base_) : (rows - 1u);
                std::memcpy(ths.data() + size_t(i) * HD, last_trunk_stacks_.data() + ri * HD, size_t(HD) * 4);
            }
            mtp_run(toks, ths, s0, false, nullptr);
        }
        mtp_kv_synced_pos_ = N;
    }

    // GPU-side draft chain: D draft steps recorded into ONE command buffer, token and stack passed via GPU copies.
    {
        uint32_t t0 = uint32_t(mtp_pending_tok_);
        ctx_.upload(*tok_ids_buf_, &t0, 4);
        ctx_.upload(*mtp_th_buf_, th0.data(), size_t(HD) * 4);
        ctx_.begin_commands();
        for (int s = 0; s < D; ++s) {
            record_mtp_pass(1u, N + uint32_t(s), true, uint32_t(s));
            if (s + 1 < D) {
                P16 ct{};
                ct.u[0] = 1u; ct.u[1] = uint32_t(s); ct.u[2] = 0u;
                ctx_.record_dispatch("gpu_copy", ct.u, sizeof(ct.u), 1, 1, 1,
                                     {{argmax_buf_.get(), 0}, {tok_ids_buf_.get(), 0}});
                P16 cs{};
                cs.u[0] = HD; cs.u[1] = 0u; cs.u[2] = 0u;
                ctx_.record_dispatch("gpu_copy", cs.u, sizeof(cs.u), (HD + 255u) / 256u, 1, 1,
                                     {{streams_buf_.get(), 0}, {mtp_th_buf_.get(), 0}});
            }
        }
        ctx_.submit_and_wait();
    }
    double draft_gpu_ms = ctx_.last_gpu_submit_ms;
    std::vector<uint32_t> draft_ids(size_t(D), 0);
    ctx_.download(*argmax_buf_, draft_ids.data(), size_t(D) * 4);
    std::vector<int64_t> drafts(size_t(D), 0);
    for (int k = 0; k < D; ++k) drafts[size_t(k)] = int64_t(draft_ids[size_t(k)]);
    double tp1 = now_s();

    // Target verify chunk inputs: [pending_old, drafts[0..D-2]] (D tokens at positions N .. N+D-1).
    std::vector<int64_t> verify_inputs;
    verify_inputs.reserve(size_t(D));
    verify_inputs.push_back(mtp_pending_tok_);
    for (int k = 0; k < D - 1; ++k) verify_inputs.push_back(drafts[size_t(k)]);

    forward_chunk_all_logits(verify_inputs, false);
    double ver_gpu_ms = ctx_.last_gpu_submit_ms;
    std::vector<uint32_t> pred_ids(size_t(D), 0);
    ctx_.download(*argmax_buf_, pred_ids.data(), size_t(D) * 4);

    std::vector<int64_t> emitted_new;
    size_t first_bad = size_t(D);
    for (int k = 0; k < D; ++k) {
        int64_t t_pred = int64_t(pred_ids[size_t(k)]);
        if (drafts[size_t(k)] != t_pred) {
            first_bad = size_t(k);
            emitted_new.insert(emitted_new.end(), drafts.begin(), drafts.begin() + std::ptrdiff_t(k));
            emitted_new.push_back(t_pred);
            break;
        }
    }
    double tp2 = now_s();

    uint32_t committed_rows = (first_bad == size_t(D)) ? uint32_t(D) : uint32_t(first_bad + 1u);
    std::vector<float> verify_stacks(size_t(committed_rows) * HD);
    ctx_.download(*streams_buf_, verify_stacks.data(), verify_stacks.size() * 4);

    if (first_bad == size_t(D)) {
        emitted_new = drafts;
        mtp_pending_tok_ = drafts.back();
        last_trunk_stacks_.swap(verify_stacks);
        last_trunk_stack_base_ = N;
    } else {
        uint32_t k = uint32_t(first_bad);
        restore_prefix_state(committed_rows);
        hist_tokens_.resize(size_t(N));
        hist_tokens_.push_back(mtp_pending_tok_);
        for (uint32_t j = 0; j < k; ++j) hist_tokens_.push_back(drafts[j]);
        mtp_pending_tok_ = emitted_new.back();
        last_trunk_stacks_.swap(verify_stacks);
        last_trunk_stack_base_ = N;
        mtp_kv_synced_pos_ = std::min(mtp_kv_synced_pos_, N);
    }

    if (mtp_prof) {
        double tp3 = now_s();
        std::printf("[mtp-round] first_bad=%zu new_tok=%zu draft_ms=%.2f (draftGPU=%.2f) verify_ms=%.2f (verGPU=%.2f) rest_ms=%.1f total=%.1f ms\n",
                    first_bad, emitted_new.size(), tp1 - tp0, draft_gpu_ms, tp2 - tp1, ver_gpu_ms, tp3 - tp2, tp3 - tp0);
        std::fflush(stdout);
    }
    mtp_stats.rounds++;
    mtp_stats.draft_proposed += D;
    mtp_stats.draft_accepted += (first_bad == size_t(D) ? D : long long(first_bad));
    mtp_stats.tokens_emitted += long long(emitted_new.size());
    return emitted_new;
}

std::vector<int64_t> Model::lookup_speculative_round(int max_draft) {
    const int D = std::clamp(max_draft, 1, 3);
    const uint32_t N = pos_;
    if (N < 4u || mtp_pending_tok_ < 0) return {};
    std::array<int64_t, 3> tail = {hist_tokens_[N - 2u], hist_tokens_[N - 1u], mtp_pending_tok_};
    size_t match = std::string::npos;
    for (size_t i = N - 3u;; --i) {
        if (hist_tokens_[i] == tail[0] && hist_tokens_[i + 1u] == tail[1] && hist_tokens_[i + 2u] == tail[2] && i + 3u < N) {
            match = i;
            break;
        }
        if (i == 0) break;
    }
    if (match == std::string::npos) return {};
    std::vector<int64_t> drafts;
    for (size_t p = match + 3u; p < N && drafts.size() < size_t(D); ++p) drafts.push_back(hist_tokens_[p]);
    if (drafts.empty()) return {};

    round_pos_ = N;
    round_pooled_done_.clear();
    for (const auto& st : attn_states_) round_pooled_done_.push_back(st.pooled_done);
    std::vector<int64_t> verify_inputs;
    verify_inputs.push_back(mtp_pending_tok_);
    for (size_t k = 0; k + 1u < drafts.size(); ++k) verify_inputs.push_back(drafts[k]);
    forward_chunk_all_logits(verify_inputs, false);
    std::vector<uint32_t> pred_ids(drafts.size());
    ctx_.download(*argmax_buf_, pred_ids.data(), pred_ids.size() * 4);

    std::vector<int64_t> emitted;
    size_t first_bad = drafts.size();
    for (size_t k = 0; k < drafts.size(); ++k) {
        if (drafts[k] != int64_t(pred_ids[k])) {
            first_bad = k;
            emitted.insert(emitted.end(), drafts.begin(), drafts.begin() + std::ptrdiff_t(k));
            emitted.push_back(int64_t(pred_ids[k]));
            break;
        }
    }
    uint32_t committed_rows = first_bad == drafts.size() ? uint32_t(drafts.size()) : uint32_t(first_bad + 1u);
    const uint32_t HD = uint32_t(cfg.hc_mult) * uint32_t(cfg.hidden_size);
    std::vector<float> verify_stacks(size_t(committed_rows) * HD);
    ctx_.download(*streams_buf_, verify_stacks.data(), verify_stacks.size() * 4);
    if (first_bad == drafts.size()) {
        emitted = drafts;
        mtp_pending_tok_ = drafts.back();
    } else {
        restore_prefix_state(committed_rows);
        hist_tokens_.resize(N);
        hist_tokens_.push_back(mtp_pending_tok_);
        for (size_t j = 0; j < first_bad; ++j) hist_tokens_.push_back(drafts[j]);
        mtp_pending_tok_ = emitted.back();
    }
    last_trunk_stacks_.swap(verify_stacks);
    last_trunk_stack_base_ = N;
    ++lookup_stats.rounds;
    lookup_stats.draft_proposed += long long(drafts.size());
    lookup_stats.draft_accepted += long long(first_bad == drafts.size() ? drafts.size() : first_bad);
    lookup_stats.tokens_emitted += long long(emitted.size());
    return emitted;
}

void Model::prepare_mtp_prefill(const std::vector<int64_t>& prompt_ids) {
    reset_state();
    run_mtp_prefill(prompt_ids);
}

void Model::run_mtp_prefill(const std::vector<int64_t>& prompt_ids, bool host_logits) {
    auto tp0 = std::chrono::steady_clock::now();
    if (prompt_ids.empty()) return;
    size_t done = 0;
    while (done < prompt_ids.size()) {
        size_t n = std::min(size_t(chunk_size_), prompt_ids.size() - done);
        std::vector<int64_t> sub(prompt_ids.begin() + std::ptrdiff_t(done), prompt_ids.begin() + std::ptrdiff_t(done + n));
        bool last = (done + n == prompt_ids.size());
        run_one_chunk(sub, last, false, host_logits || !last, last && !host_logits);
        uint32_t base_pos = pos_ - uint32_t(n);
        if (last) {
            const uint32_t HD = uint32_t(cfg.hc_mult) * uint32_t(cfg.hidden_size);
            last_trunk_stacks_.assign(HD, 0.0f);
            ctx_.download(*streams_buf_, last_trunk_stacks_.data(), size_t(HD) * 4ull,
                          uint64_t(n - 1u) * HD * 4ull);
            last_trunk_stack_base_ = base_pos + uint32_t(n) - 1u;
        }
        ctx_.begin_commands();
        record_mtp_pass(uint32_t(n), base_pos, false, 0, streams_buf_.get());
        ctx_.submit_and_wait();
        mtp_kv_synced_pos_ = pos_;
        done += n;
    }
    prefill_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    gpu_ms_accum = 0.0;
    wall_ms_accum = 0.0;
}

namespace {

struct DiskPromptHeader {
    char magic[8];
    uint64_t model_hash = 0, ids_hash = 0, total_bytes = 0;
    uint64_t ids_count = 0, logits_count = 0, trunk_count = 0, created_ms = 0;
    uint32_t pos = 0, last_chunk_rows = 0, last_trunk_stack_base = 0, mtp_kv_synced_pos = 0;
    uint32_t use_mtp = 0, gdn_count = 0, attn_count = 0, has_ple = 0;
    uint32_t pooled_done[16]{};
};

uint64_t prompt_clock_ms() {
    return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

} // namespace

static uint32_t prefix_cache_entries() {
    const char* env = std::getenv("STRIXWIN_PREFIX_CACHE_ENTRIES");
    return env ? uint32_t(std::clamp(std::atoi(env), 1, 4)) : 4u;
}

static bool paged_prompt_cache_enabled() {
    const char* env = std::getenv("STRIXWIN_PREFIX_CACHE_PAGED");
    return env == nullptr || std::atoi(env) != 0;
}

void Model::convert_kv_h16_range(AttnState& st, uint32_t from_pos, uint32_t to_pos) {
    if (!st.k_cache_h || !st.v_cache_h || to_pos <= from_pos) {
        if (to_pos > st.kv_h16_done) st.kv_h16_done = to_pos;
        return;
    }
    const uint32_t rows = (to_pos - from_pos) * uint32_t(cfg.num_kv_heads);
    P16 hc{};
    hc.u[0] = rows; hc.u[1] = uint32_t(cfg.head_dim);
    hc.u[2] = from_pos * uint32_t(cfg.num_kv_heads) * uint32_t(cfg.head_dim);
    hc.u[3] = uint32_t(cfg.head_dim); hc.u[4] = uint32_t(cfg.head_dim);
    uint64_t out_off = uint64_t(from_pos) * cfg.num_kv_heads * cfg.head_dim * 2ull;
    ctx_.record_dispatch("f32_to_f16", hc.u, sizeof(hc.u), 1, rows, 1,
                         {{st.k_cache.get(), 0}, {st.k_cache_h.get(), out_off}});
    ctx_.record_dispatch("f32_to_f16", hc.u, sizeof(hc.u), 1, rows, 1,
                         {{st.v_cache.get(), 0}, {st.v_cache_h.get(), out_off}});
    st.kv_h16_done = to_pos;
}

void Model::refresh_kv_h16_mirrors() {
    bool needed = false;
    for (const auto& st : attn_states_) {
        if (st.k_cache_h && st.kv_h16_done < pos_) { needed = true; break; }
    }
    if (!needed) return;
    ctx_.begin_commands();
    for (auto& st : attn_states_) convert_kv_h16_range(st, st.kv_h16_done, pos_);
    ctx_.submit_and_wait();
}

void Model::save_prompt_prefix_cache(const std::vector<int64_t>& prompt_ids, bool use_mtp) {
    save_prompt_cache(prompt_ids, use_mtp);
}

void Model::spill_prompt_cache(PromptCacheState& cache) {
    if (!disk_writer_ || !cache.valid || cache.ids.empty()) return;
    try {
        DiskPromptHeader header{};
        std::memcpy(header.magic, "SWPC0001", 8);
        header.model_hash = prompt_disk_model_hash_;
        header.ids_hash = fnv1a_bytes(cache.ids.data(), cache.ids.size() * sizeof(cache.ids[0]));
        header.ids_count = cache.ids.size();
        header.logits_count = cache.last_logits.size();
        header.trunk_count = cache.last_trunk_stacks.size();
        header.created_ms = prompt_clock_ms();
        header.pos = cache.pos;
        header.last_chunk_rows = cache.last_chunk_rows;
        header.last_trunk_stack_base = cache.last_trunk_stack_base;
        header.mtp_kv_synced_pos = cache.mtp_kv_synced_pos;
        header.use_mtp = cache.use_mtp;
        header.gdn_count = uint32_t(cache.gdn_states.size());
        header.attn_count = uint32_t(cache.attn_states.size());
        header.has_ple = cache.ple_conv_state != nullptr;
        if (header.attn_count > 16 || header.gdn_count != gdn_states_.size() ||
            header.attn_count != attn_states_.size() || header.logits_count != size_t(cfg.vocab_size)) return;
        const uint64_t kv_row_bytes = uint64_t(cfg.num_kv_heads) * cfg.head_dim * 4ull;
        const uint64_t idx_row_bytes = uint64_t(cfg.indexer_head_dim) * 4ull;
        uint64_t total = sizeof(DiskPromptHeader) + header.ids_count * 8ull +
                         header.logits_count * 4ull + header.trunk_count * 4ull;
        for (const auto& state : cache.gdn_states)
            total += state.conv_state->size + state.recur_state->size;
        for (size_t i = 0; i < cache.attn_states.size(); ++i) {
            const auto& state = cache.attn_states[i];
            header.pooled_done[i] = state.pooled_done;
            total += 2ull * cache.pos * kv_row_bytes + uint64_t(cache.pos) * idx_row_bytes;
            total += uint64_t(state.pooled_done) * idx_row_bytes;
        }
        if (cache.ple_conv_state) total += cache.ple_conv_state->size;
        header.total_bytes = total;
        const size_t prefix_size = static_cast<size_t>(sizeof(DiskPromptHeader) + header.ids_count * 8ull +
                                   header.logits_count * 4ull + header.trunk_count * 4ull);
        std::vector<uint8_t> prefix(prefix_size);
        size_t offset = 0;
        auto append_host = [&](const void* source, uint64_t size) {
            if (size == 0) return;
            std::memcpy(prefix.data() + offset, source, static_cast<size_t>(size));
            offset += static_cast<size_t>(size);
        };
        append_host(&header, sizeof(header));
        append_host(cache.ids.data(), header.ids_count * 8ull);
        append_host(cache.last_logits.data(), header.logits_count * 4ull);
        append_host(cache.last_trunk_stacks.data(), header.trunk_count * 4ull);
        std::vector<AsyncDiskWriter::Segment> segments;
        auto append_gpu = [&](const std::shared_ptr<GpuBuffer>& source, uint64_t size, uint64_t source_offset = 0) {
            if (size == 0) return;
            if (!source || !source->mapped) throw std::runtime_error("prompt cache buffer is not host mapped");
            segments.push_back({source, size, source_offset});
        };
        for (const auto& state : cache.gdn_states) {
            append_gpu(state.conv_state, state.conv_state->size);
            append_gpu(state.recur_state, state.recur_state->size);
        }
        if (cache.pages.empty()) {
            for (const auto& state : cache.attn_states) {
                append_gpu(state.k_cache, uint64_t(cache.pos) * kv_row_bytes);
                append_gpu(state.v_cache, uint64_t(cache.pos) * kv_row_bytes);
                append_gpu(state.idx_raw_k, uint64_t(cache.pos) * idx_row_bytes);
                append_gpu(state.pooled_keys, uint64_t(state.pooled_done) * idx_row_bytes);
            }
        } else {
            for (size_t i = 0; i < cache.attn_states.size(); ++i) {
                for (const auto& page : cache.pages)
                    append_gpu(page->k_cache, uint64_t(page->count) * kv_row_bytes,
                               uint64_t(i) * page->count * kv_row_bytes);
                for (const auto& page : cache.pages)
                    append_gpu(page->v_cache, uint64_t(page->count) * kv_row_bytes,
                               uint64_t(i) * page->count * kv_row_bytes);
                for (const auto& page : cache.pages)
                    append_gpu(page->idx_raw_k, uint64_t(page->count) * idx_row_bytes,
                               uint64_t(i) * page->count * idx_row_bytes);
                const uint32_t state_pooled = cache.attn_states[i].pooled_done;
                for (const auto& page : cache.pages) {
                    const uint32_t pool_start = page->start / 4u;
                    const uint32_t pooled = state_pooled > pool_start
                        ? std::min(page->pooled_count, state_pooled - pool_start) : 0u;
                    append_gpu(page->pooled_keys, uint64_t(pooled) * idx_row_bytes,
                               uint64_t(i) * page->pooled_count * idx_row_bytes);
                }
            }
        }
        if (cache.ple_conv_state) append_gpu(cache.ple_conv_state, cache.ple_conv_state->size);
        char name[160];
        std::snprintf(name, sizeof(name), "sw-%016llx-%llu-%u-%u.swprompt",
                      static_cast<unsigned long long>(header.ids_hash),
                      static_cast<unsigned long long>(header.created_ms), header.pos, header.use_mtp);
        const char* gib_env = std::getenv("STRIXWIN_PREFIX_CACHE_DISK_GIB");
        const uint64_t gib = gib_env ? uint64_t(std::clamp(std::atoi(gib_env), 4, 512)) : 64ull;
        if (disk_writer_->enqueue(join_path(prompt_disk_dir_, name), std::move(prefix), std::move(segments),
                                  gib * 1024ull * 1024ull * 1024ull)) {
            for (auto& state : cache.gdn_states) {
                state.conv_state.reset();
                state.recur_state.reset();
            }
            for (auto& state : cache.attn_states) {
                state.k_cache.reset();
                state.v_cache.reset();
                state.idx_raw_k.reset();
                state.pooled_keys.reset();
            }
            cache.pages.clear();
            cache.ple_conv_state.reset();
        }
    } catch (const std::exception& e) {
        std::cerr << "[strixwin] prompt disk spill preparation failed: " << e.what() << "\n";
    }
}

void Model::retire_prompt_cache(PromptCacheState& cache) {
    if (cache.valid) spill_prompt_cache(cache);
    cache.valid = false;
    cache.ids.clear();
    cache.attention_bytes = 0;
}

size_t Model::restore_disk_prompt_cache(const std::vector<int64_t>& prompt_ids, bool use_mtp) {
    if (!disk_writer_ || prompt_disk_dir_.empty()) return 0;
    struct Candidate { DiskPromptHeader header; std::vector<int64_t> ids; std::filesystem::path path; };
    std::optional<Candidate> selected;
    std::error_code ec;
    for (const auto& item : std::filesystem::directory_iterator(prompt_disk_dir_, ec)) {
        if (ec || !item.is_regular_file() || item.path().extension() != ".swprompt") continue;
        std::ifstream in(item.path(), std::ios::binary);
        DiskPromptHeader header{};
        in.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!in || std::memcmp(header.magic, "SWPC0001", 8) != 0 ||
            header.model_hash != prompt_disk_model_hash_ || (header.use_mtp != uint32_t(use_mtp) && !header.use_mtp) ||
            header.ids_count == 0 || header.ids_count > prompt_ids.size() || header.pos != header.ids_count ||
            header.gdn_count != gdn_states_.size() || header.attn_count != attn_states_.size() ||
            header.attn_count > 16 || header.logits_count != size_t(cfg.vocab_size) ||
            header.total_bytes != item.file_size()) continue;
        if (selected && (header.ids_count < selected->header.ids_count ||
            (header.ids_count == selected->header.ids_count && header.created_ms <= selected->header.created_ms))) continue;
        std::vector<int64_t> ids(static_cast<size_t>(header.ids_count));
        in.read(reinterpret_cast<char*>(ids.data()), std::streamsize(ids.size() * sizeof(ids[0])));
        if (!in || !std::equal(ids.begin(), ids.end(), prompt_ids.begin())) continue;
        const uint64_t actual_hash = fnv1a_bytes(ids.data(), ids.size() * sizeof(ids[0]));
        if (actual_hash != header.ids_hash) continue;
        selected = Candidate{header, std::move(ids), item.path()};
    }
    if (!selected) return 0;
    Candidate candidate = std::move(*selected);
    std::ifstream in(candidate.path, std::ios::binary);
    in.seekg(sizeof(DiskPromptHeader) + candidate.header.ids_count * 8ull);
    last_logits_.resize(static_cast<size_t>(candidate.header.logits_count));
    last_trunk_stacks_.resize(static_cast<size_t>(candidate.header.trunk_count));
    in.read(reinterpret_cast<char*>(last_logits_.data()), std::streamsize(last_logits_.size() * 4ull));
    in.read(reinterpret_cast<char*>(last_trunk_stacks_.data()), std::streamsize(last_trunk_stacks_.size() * 4ull));
    if (!in) return 0;
    std::vector<uint8_t> staging(64ull * 1024ull * 1024ull);
    auto read_upload = [&](GpuBuffer& destination, uint64_t bytes) {
        uint64_t done = 0;
        while (done < bytes) {
            const size_t count = static_cast<size_t>(std::min<uint64_t>(staging.size(), bytes - done));
            in.read(reinterpret_cast<char*>(staging.data()), std::streamsize(count));
            if (!in || size_t(in.gcount()) != count) throw std::runtime_error("truncated prompt disk cache");
            ctx_.upload(destination, staging.data(), count, done);
            done += count;
        }
    };
    try {
        for (auto& state : gdn_states_) {
            read_upload(*state.conv_state, state.conv_state->size);
            read_upload(*state.recur_state, state.recur_state->size);
        }
        const uint64_t kv_row_bytes = uint64_t(cfg.num_kv_heads) * cfg.head_dim * 4ull;
        const uint64_t idx_row_bytes = uint64_t(cfg.indexer_head_dim) * 4ull;
        for (size_t i = 0; i < attn_states_.size(); ++i) {
            auto& state = attn_states_[i];
            read_upload(*state.k_cache, uint64_t(candidate.header.pos) * kv_row_bytes);
            read_upload(*state.v_cache, uint64_t(candidate.header.pos) * kv_row_bytes);
            read_upload(*state.idx_raw_k, uint64_t(candidate.header.pos) * idx_row_bytes);
            read_upload(*state.pooled_keys, uint64_t(candidate.header.pooled_done[i]) * idx_row_bytes);
            state.pooled_done = candidate.header.pooled_done[i];
            state.kv_h16_done = 0;
        }
        if (candidate.header.has_ple) read_upload(*ple_conv_state_buf_, ple_conv_state_buf_->size);
        ctx_.upload(*logits_buf_, last_logits_.data(), last_logits_.size() * 4ull);
    } catch (const std::exception& e) {
        std::cerr << "[strixwin] prompt disk restore failed: " << e.what() << "\n";
        reset_state();
        return 0;
    }
    pos_ = candidate.header.pos;
    last_chunk_rows_ = candidate.header.last_chunk_rows;
    last_trunk_stack_base_ = candidate.header.last_trunk_stack_base;
    mtp_kv_synced_pos_ = candidate.header.mtp_kv_synced_pos;
    hist_tokens_ = std::move(candidate.ids);
    mtp_pending_tok_ = -1;
    hc_pending_ = false;
    hc_pending_sub_out_ = nullptr;
    gpu_ms_accum = 0.0;
    wall_ms_accum = 0.0;
    last_prefix_reuse_ = pos_;
    live_session_ = true;
    live_use_mtp_ = use_mtp;
    last_logits_ready_ = true;
    gpu_argmax_ready_ = false;
    return pos_;
}

void Model::save_prompt_cache(const std::vector<int64_t>& prompt_ids, bool use_mtp) {
    if (prompt_ids.empty() || prompt_ids.size() != size_t(pos_)) return;
    ensure_last_logits();
    prompt_caches_.resize(prefix_cache_entries());
    PromptCacheState* selected = nullptr;
    for (auto& entry : prompt_caches_) {
        if (entry.valid && entry.use_mtp == use_mtp && entry.ids == prompt_ids) {
            selected = &entry;
            break;
        }
    }
    if (!selected) {
        for (auto& entry : prompt_caches_) {
            if (!entry.valid) { selected = &entry; break; }
        }
    }
    if (!selected) {
        const bool incoming_short = prompt_ids.size() < 2048u;
        if (incoming_short) {
            for (auto& entry : prompt_caches_) {
                if (!entry.valid || entry.ids.size() >= 2048u) continue;
                if (!selected || entry.last_used < selected->last_used) selected = &entry;
            }
            if (!selected) return;
        } else {
            selected = &prompt_caches_.front();
            for (auto& entry : prompt_caches_)
                if (entry.last_used < selected->last_used) selected = &entry;
        }
    }
    PromptCacheState& prompt_cache_ = *selected;
    if (prompt_cache_.valid && prompt_cache_.ids != prompt_ids) spill_prompt_cache(prompt_cache_);
    prompt_cache_.valid = false;
    auto alloc_like = [&](std::shared_ptr<GpuBuffer>& dst, const std::shared_ptr<GpuBuffer>& src) {
        if (!dst || dst->size != src->size) dst = ctx_.create_buffer(src->size, disk_writer_ == nullptr, 0, false);
    };
    uint64_t kv_row_bytes = uint64_t(cfg.num_kv_heads) * cfg.head_dim * 4ull;
    uint64_t idx_row_bytes = uint64_t(cfg.indexer_head_dim) * 4ull;
    uint64_t attention_bytes = 0;
    for (const auto& st : attn_states_) {
        attention_bytes += 2ull * pos_ * kv_row_bytes + uint64_t(pos_) * idx_row_bytes;
        attention_bytes += uint64_t(st.pooled_done) * idx_row_bytes;
    }
    if (attention_bytes > 16ull * 1024ull * 1024ull * 1024ull) {
        prompt_cache_.ids.clear();
        return;
    }
    const bool paged = paged_prompt_cache_enabled();
    const char* cache_gib_env = std::getenv("STRIXWIN_PREFIX_CACHE_GIB");
    const uint64_t cache_gib = cache_gib_env ? uint64_t(std::clamp(std::atoi(cache_gib_env), 4, 32)) : 16ull;
    const uint64_t cache_budget = cache_gib * 1024ull * 1024ull * 1024ull;
    auto cached_bytes_except = [&](const PromptCacheState* skip) {
        uint64_t total = 0;
        for (const auto& entry : prompt_caches_)
            if (entry.valid && &entry != skip) total += entry.attention_bytes;
        return total;
    };
    if (!paged) {
        while (cached_bytes_except(&prompt_cache_) + attention_bytes > cache_budget) {
            PromptCacheState* victim = nullptr;
            for (auto& entry : prompt_caches_) {
                if (!entry.valid || &entry == &prompt_cache_) continue;
                if (!victim || entry.last_used < victim->last_used) victim = &entry;
            }
            if (!victim) break;
            retire_prompt_cache(*victim);
        }
        if (cached_bytes_except(&prompt_cache_) + attention_bytes > cache_budget) {
            prompt_cache_.ids.clear();
            return;
        }
    }
    auto alloc_attention = [&](std::shared_ptr<GpuBuffer>& dst, const std::shared_ptr<GpuBuffer>& src, uint64_t bytes) {
        uint64_t required = std::max<uint64_t>(256ull, bytes);
        if (!dst || dst->size < required) {
            uint64_t grown = dst ? std::max(required, uint64_t(dst->size) * 2ull) : required;
            dst = ctx_.create_buffer(std::min<uint64_t>(src->size, grown), disk_writer_ == nullptr, 0, false);
        }
    };
    prompt_cache_.gdn_states.resize(gdn_states_.size());
    for (size_t i = 0; i < gdn_states_.size(); ++i) {
        alloc_like(prompt_cache_.gdn_states[i].conv_state, gdn_states_[i].conv_state);
        alloc_like(prompt_cache_.gdn_states[i].recur_state, gdn_states_[i].recur_state);
    }
    prompt_cache_.attn_states.resize(attn_states_.size());
    for (size_t i = 0; i < attn_states_.size(); ++i)
        prompt_cache_.attn_states[i].pooled_done = attn_states_[i].pooled_done;
    if (paged) {
        constexpr uint32_t page_tokens = 2048u;
        std::vector<std::shared_ptr<PromptPage>> new_pages;
        for (uint32_t start = 0; start < pos_; start += page_tokens) {
            const uint32_t count = std::min(page_tokens, pos_ - start);
            const uint32_t pool_start = start / 4u;
            const uint32_t pool_end = (start + count) / 4u;
            uint32_t max_pooled = 0;
            for (const auto& state : attn_states_) max_pooled = std::max(max_pooled, state.pooled_done);
            const uint32_t pooled_count = max_pooled > pool_start ? std::min(pool_end, max_pooled) - pool_start : 0u;
            std::shared_ptr<PromptPage> page;
            const size_t page_index = start / page_tokens;
            for (auto& entry : prompt_caches_) {
                if ((!entry.valid && &entry != &prompt_cache_) || entry.ids.size() < size_t(start + count) ||
                    (entry.use_mtp != use_mtp && !entry.use_mtp) || page_index >= entry.pages.size()) continue;
                auto candidate = entry.pages[page_index];
                if (!candidate || candidate->start != start || candidate->count != count) continue;
                if (!std::equal(prompt_ids.begin() + start, prompt_ids.begin() + start + count,
                                entry.ids.begin() + start)) continue;
                page = candidate;
                page->populate = false;
                break;
            }
            if (!page) {
                page = std::make_shared<PromptPage>();
                page->start = start;
                page->count = count;
                page->pooled_count = pooled_count;
                const uint64_t states = attn_states_.size();
                page->k_cache = ctx_.create_buffer(std::max<uint64_t>(256, states * count * kv_row_bytes),
                                                   disk_writer_ == nullptr, 0, false);
                page->v_cache = ctx_.create_buffer(std::max<uint64_t>(256, states * count * kv_row_bytes),
                                                   disk_writer_ == nullptr, 0, false);
                page->idx_raw_k = ctx_.create_buffer(std::max<uint64_t>(256, states * count * idx_row_bytes),
                                                     disk_writer_ == nullptr, 0, false);
                if (pooled_count)
                    page->pooled_keys = ctx_.create_buffer(states * pooled_count * idx_row_bytes,
                                                           disk_writer_ == nullptr, 0, false);
                page->allocation_bytes = page->k_cache->size + page->v_cache->size + page->idx_raw_k->size +
                                         (page->pooled_keys ? page->pooled_keys->size : 0);
            }
            new_pages.push_back(page);
        }
        auto paged_bytes_with_new = [&] {
            uint64_t total = 0;
            std::unordered_set<const PromptPage*> seen;
            for (const auto& entry : prompt_caches_) {
                if (!entry.valid || &entry == &prompt_cache_) continue;
                if (entry.pages.empty()) { total += entry.attention_bytes; continue; }
                for (const auto& existing : entry.pages)
                    if (seen.insert(existing.get()).second) total += existing->allocation_bytes;
            }
            for (const auto& page : new_pages)
                if (seen.insert(page.get()).second) total += page->allocation_bytes;
            return total;
        };
        while (paged_bytes_with_new() > cache_budget) {
            PromptCacheState* victim = nullptr;
            for (auto& entry : prompt_caches_) {
                if (!entry.valid || &entry == &prompt_cache_) continue;
                if (!victim || entry.last_used < victim->last_used) victim = &entry;
            }
            if (!victim) break;
            retire_prompt_cache(*victim);
        }
        if (paged_bytes_with_new() > cache_budget) {
            prompt_cache_.ids.clear();
            return;
        }
        prompt_cache_.pages = std::move(new_pages);
    } else {
        prompt_cache_.pages.clear();
        for (size_t i = 0; i < attn_states_.size(); ++i) {
            alloc_attention(prompt_cache_.attn_states[i].k_cache, attn_states_[i].k_cache, uint64_t(pos_) * kv_row_bytes);
            alloc_attention(prompt_cache_.attn_states[i].v_cache, attn_states_[i].v_cache, uint64_t(pos_) * kv_row_bytes);
            alloc_attention(prompt_cache_.attn_states[i].idx_raw_k, attn_states_[i].idx_raw_k, uint64_t(pos_) * idx_row_bytes);
            alloc_attention(prompt_cache_.attn_states[i].pooled_keys, attn_states_[i].pooled_keys,
                            uint64_t(attn_states_[i].pooled_done) * idx_row_bytes);
        }
    }
    if (has_ple_ && ple_conv_state_buf_) alloc_like(prompt_cache_.ple_conv_state, ple_conv_state_buf_);
    alloc_like(prompt_cache_.logits, logits_buf_);
    prompt_cache_.pos = pos_;
    prompt_cache_.last_chunk_rows = last_chunk_rows_;
    prompt_cache_.last_trunk_stack_base = last_trunk_stack_base_;
    prompt_cache_.mtp_kv_synced_pos = mtp_kv_synced_pos_;
    transfer_prompt_cache_state(true, prompt_cache_);
    for (auto& page : prompt_cache_.pages) page->populate = false;
    prompt_cache_.ids = prompt_ids;
    prompt_cache_.last_logits = last_logits_;
    prompt_cache_.last_trunk_stacks = last_trunk_stacks_;
    prompt_cache_.use_mtp = use_mtp;
    prompt_cache_.last_used = ++prompt_cache_clock_;
    prompt_cache_.attention_bytes = attention_bytes;
    prompt_cache_.valid = true;
}

size_t Model::restore_prompt_cache(const std::vector<int64_t>& prompt_ids, bool use_mtp) {
    prompt_caches_.resize(prefix_cache_entries());
    PromptCacheState* selected = nullptr;
    for (auto& entry : prompt_caches_) {
        if (!entry.valid || (entry.use_mtp != use_mtp && !entry.use_mtp) || entry.ids.empty() || entry.ids.size() > prompt_ids.size()) continue;
        if (!std::equal(entry.ids.begin(), entry.ids.end(), prompt_ids.begin())) continue;
        if (!selected || entry.ids.size() > selected->ids.size() ||
            (entry.ids.size() == selected->ids.size() && entry.last_used > selected->last_used)) selected = &entry;
    }
    if (!selected) return restore_disk_prompt_cache(prompt_ids, use_mtp);
    PromptCacheState& prompt_cache_ = *selected;
    transfer_prompt_cache_state(false, prompt_cache_);
    pos_ = prompt_cache_.pos;
    last_chunk_rows_ = prompt_cache_.last_chunk_rows;
    hist_tokens_ = prompt_cache_.ids;
    last_logits_ = prompt_cache_.last_logits;
    last_trunk_stacks_ = prompt_cache_.last_trunk_stacks;
    last_trunk_stack_base_ = prompt_cache_.last_trunk_stack_base;
    mtp_kv_synced_pos_ = prompt_cache_.mtp_kv_synced_pos;
    mtp_pending_tok_ = -1;
    hc_pending_ = false;
    hc_pending_sub_out_ = nullptr;
    for (size_t i = 0; i < attn_states_.size(); ++i)
        attn_states_[i].pooled_done = prompt_cache_.attn_states[i].pooled_done;
    gpu_ms_accum = 0.0;
    wall_ms_accum = 0.0;
    last_prefix_reuse_ = prompt_cache_.pos;
    prompt_cache_.last_used = ++prompt_cache_clock_;
    for (auto& st : attn_states_) st.kv_h16_done = 0;
    live_session_ = true;
    live_use_mtp_ = use_mtp;
    last_logits_ready_ = true;
    gpu_argmax_ready_ = false;
    return prompt_cache_.pos;
}

bool Model::live_prefix_match(const std::vector<int64_t>& prompt_ids, bool use_mtp) const {
    if (!live_session_ || (live_use_mtp_ != use_mtp && !live_use_mtp_) || pos_ == 0) return false;
    if (hist_tokens_.size() != size_t(pos_) || prompt_ids.size() < hist_tokens_.size()) return false;
    return std::equal(hist_tokens_.begin(), hist_tokens_.end(), prompt_ids.begin());
}

void Model::transfer_prompt_cache_state(bool save, PromptCacheState& cache) {
    PromptCacheState& prompt_cache_ = cache;
    std::vector<VkContext::CopyRegion> copies;
    copies.reserve(gdn_states_.size() * 2 + attn_states_.size() * 6 + 2);
    auto add = [&](const std::shared_ptr<GpuBuffer>& live, const std::shared_ptr<GpuBuffer>& cached, uint64_t bytes) {
        if (bytes == 0) return;
        copies.push_back(save ? VkContext::CopyRegion{live.get(), cached.get(), bytes, 0, 0}
                              : VkContext::CopyRegion{cached.get(), live.get(), bytes, 0, 0});
    };
    auto add_region = [&](const std::shared_ptr<GpuBuffer>& live, const std::shared_ptr<GpuBuffer>& cached,
                          uint64_t bytes, uint64_t live_offset, uint64_t cached_offset) {
        if (bytes == 0) return;
        copies.push_back(save ? VkContext::CopyRegion{live.get(), cached.get(), bytes, live_offset, cached_offset}
                              : VkContext::CopyRegion{cached.get(), live.get(), bytes, cached_offset, live_offset});
    };
    for (size_t i = 0; i < gdn_states_.size(); ++i) {
        add(gdn_states_[i].conv_state, prompt_cache_.gdn_states[i].conv_state, gdn_states_[i].conv_state->size);
        add(gdn_states_[i].recur_state, prompt_cache_.gdn_states[i].recur_state, gdn_states_[i].recur_state->size);
    }
    uint32_t len = save ? pos_ : prompt_cache_.pos;
    uint64_t kv_row_bytes = uint64_t(cfg.num_kv_heads) * cfg.head_dim * 4ull;
    uint64_t idx_row_bytes = uint64_t(cfg.indexer_head_dim) * 4ull;
    if (prompt_cache_.pages.empty()) {
        for (size_t i = 0; i < attn_states_.size(); ++i) {
            add(attn_states_[i].k_cache, prompt_cache_.attn_states[i].k_cache, len * kv_row_bytes);
            add(attn_states_[i].v_cache, prompt_cache_.attn_states[i].v_cache, len * kv_row_bytes);
            add(attn_states_[i].idx_raw_k, prompt_cache_.attn_states[i].idx_raw_k, len * idx_row_bytes);
            uint32_t pooled = save ? attn_states_[i].pooled_done : prompt_cache_.attn_states[i].pooled_done;
            add(attn_states_[i].pooled_keys, prompt_cache_.attn_states[i].pooled_keys, uint64_t(pooled) * idx_row_bytes);
        }
    } else {
        for (const auto& page : prompt_cache_.pages) {
            if (save && !page->populate) continue;
            for (size_t i = 0; i < attn_states_.size(); ++i) {
                add_region(attn_states_[i].k_cache, page->k_cache, uint64_t(page->count) * kv_row_bytes,
                           uint64_t(page->start) * kv_row_bytes, uint64_t(i) * page->count * kv_row_bytes);
                add_region(attn_states_[i].v_cache, page->v_cache, uint64_t(page->count) * kv_row_bytes,
                           uint64_t(page->start) * kv_row_bytes, uint64_t(i) * page->count * kv_row_bytes);
                add_region(attn_states_[i].idx_raw_k, page->idx_raw_k, uint64_t(page->count) * idx_row_bytes,
                           uint64_t(page->start) * idx_row_bytes, uint64_t(i) * page->count * idx_row_bytes);
                const uint32_t pool_start = page->start / 4u;
                const uint32_t total_pooled = save ? attn_states_[i].pooled_done : prompt_cache_.attn_states[i].pooled_done;
                const uint32_t pooled = total_pooled > pool_start ? std::min(page->pooled_count, total_pooled - pool_start) : 0u;
                add_region(attn_states_[i].pooled_keys, page->pooled_keys, uint64_t(pooled) * idx_row_bytes,
                           uint64_t(pool_start) * idx_row_bytes, uint64_t(i) * page->pooled_count * idx_row_bytes);
            }
        }
    }
    if (has_ple_ && ple_conv_state_buf_)
        add(ple_conv_state_buf_, prompt_cache_.ple_conv_state, ple_conv_state_buf_->size);
    add(logits_buf_, prompt_cache_.logits, logits_buf_->size);
    ctx_.begin_commands();
    ctx_.record_copy_batch(copies);
    ctx_.submit_and_wait();
}

void Model::prepare_prompt_prefill(const std::vector<int64_t>& prompt_ids, bool use_mtp, bool save_cache,
                                  bool host_logits, const std::vector<uint32_t>& checkpoints) {
    static const bool cache_disabled = std::getenv("STRIXWIN_NO_PREFIX_CACHE") != nullptr;
    const bool cache_enabled = !cache_disabled && !dflash2_;
    last_prefix_reuse_ = 0;
    if (prompt_ids.empty()) { reset_state(); return; }
    size_t reused = 0;
    if (live_prefix_match(prompt_ids, use_mtp)) {
        reused = pos_;
        last_prefix_reuse_ = pos_;
        mtp_pending_tok_ = -1;
        hc_pending_ = false;
        hc_pending_sub_out_ = nullptr;
        gpu_argmax_ready_ = false;
        if (!host_logits) {
            ctx_.begin_commands();
            P16 am{};
            am.u[0] = uint32_t(cfg.vocab_size); am.u[1] = 0; am.u[2] = 0;
            ctx_.record_dispatch("argmax", am.u, sizeof(am.u), 1, 1, 1,
                                 {{logits_buf_.get(), 0}, {argmax_buf_.get(), 0}});
            ctx_.submit_and_wait();
            gpu_argmax_ready_ = true;
        }
    } else if (cache_enabled) {
        reused = restore_prompt_cache(prompt_ids, use_mtp);
        if (reused == prompt_ids.size() && !host_logits) {
            ctx_.begin_commands();
            P16 am{};
            am.u[0] = uint32_t(cfg.vocab_size); am.u[1] = 0; am.u[2] = 0;
            ctx_.record_dispatch("argmax", am.u, sizeof(am.u), 1, 1, 1,
                                 {{logits_buf_.get(), 0}, {argmax_buf_.get(), 0}});
            ctx_.submit_and_wait();
            gpu_argmax_ready_ = true;
        }
    }
    auto prefill_from = [&](size_t start) {
        size_t done = start;
        auto run_to = [&](size_t end) {
            if (end <= done) return;
            std::vector<int64_t> segment(prompt_ids.begin() + std::ptrdiff_t(done), prompt_ids.begin() + std::ptrdiff_t(end));
            if (use_mtp) run_mtp_prefill(segment, host_logits);
            else forward_chunk(segment, true, host_logits, !host_logits);
            done = end;
            if (end < prompt_ids.size()) {
                std::vector<int64_t> prefix(prompt_ids.begin(), prompt_ids.begin() + std::ptrdiff_t(end));
                save_prompt_cache(prefix, use_mtp);
            }
        };
        for (uint32_t cp : checkpoints) {
            if (cp > done && cp < prompt_ids.size()) run_to(cp);
        }
        run_to(prompt_ids.size());
    };
    if (reused == 0) {
        reset_state();
        prefill_from(0);
    } else if (reused < prompt_ids.size()) {
        prefill_from(reused);
    }
    live_session_ = true;
    live_use_mtp_ = use_mtp;
    if (save_cache && cache_enabled) save_prompt_cache(prompt_ids, use_mtp);
}

void Model::save_generation_cache(bool use_mtp) {
    static const bool cache_disabled = std::getenv("STRIXWIN_NO_PREFIX_CACHE") != nullptr;
    const bool cache_enabled = !cache_disabled && !dflash2_;
    if (!cache_enabled || hist_tokens_.empty() || hist_tokens_.size() != size_t(pos_)) return;
    save_prompt_cache(hist_tokens_, use_mtp);
}

std::vector<int64_t> Model::generate_greedy(const std::vector<int64_t>& prompt_ids, int max_new_tokens,
                                            int num_draft_tokens, int eos_token) {
    reset_state();
    std::vector<int64_t> out;
    if (prompt_ids.empty() || max_new_tokens <= 0) return out;
    auto is_eos = [&](int64_t t) {
        return t == 248046 || t == 248044 || t == int64_t(tok_->eos_token_id()) || (eos_token >= 0 && t == eos_token);
    };

    bool use_mtp = (num_draft_tokens > 0 && has_mtp_);
    bool stop = false;
    if (use_mtp) {
        prepare_mtp_prefill(prompt_ids);
        int64_t t0 = mtp_begin_greedy();
        if (!is_eos(t0)) out.push_back(t0); else stop = true;
    } else {
        auto tp0 = std::chrono::steady_clock::now();
        int64_t first_tok = forward_chunk_argmax_gpu(prompt_ids);
        prefill_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        gpu_ms_accum = 0.0; wall_ms_accum = 0.0;
        if (!is_eos(first_tok)) out.push_back(first_tok); else stop = true;
        if (num_draft_tokens == -2) {
            mtp_pending_tok_ = first_tok;
            while (int(out.size()) < max_new_tokens && !stop) {
                auto batch = lookup_speculative_round(3);
                if (batch.empty()) {
                    int64_t t = forward_chunk_argmax_gpu({out.back()});
                    if (is_eos(t)) break;
                    out.push_back(t);
                    mtp_pending_tok_ = t;
                    continue;
                }
                for (int64_t t : batch) {
                    if (is_eos(t)) { stop = true; break; }
                    out.push_back(t);
                    if (int(out.size()) >= max_new_tokens) break;
                }
            }
            return out;
        }
        while (int(out.size()) < max_new_tokens && !stop) {
            int64_t t = forward_chunk_argmax_gpu({out.back()});
            if (is_eos(t)) break;
            out.push_back(t);
        }
        return out;
    }
    if (use_mtp) { gpu_ms_accum = 0.0; wall_ms_accum = 0.0; }
    while (int(out.size()) < max_new_tokens && !stop) {
        auto batch = mtp_speculative_round(num_draft_tokens, eos_token);
        for (int64_t t : batch) {
            if (is_eos(t)) { stop = true; break; }
            out.push_back(t);
            if (int(out.size()) >= max_new_tokens) break;
        }
    }
    return out;
}

std::vector<uint32_t> Model::debug_ngram_rows(const std::vector<int64_t>& ids_chunk) const {
    Model* self = const_cast<Model*>(this);
    std::vector<uint32_t> rows;
    self->compute_ngram_rows(ids_chunk, pos_, uint32_t(ids_chunk.size()), rows);
    return rows;
}
std::vector<float> Model::debug_read_vec(int which, uint32_t count) const {
    Model* self = const_cast<Model*>(this);
    std::vector<float> out(count, 0.0f);
    GpuBuffer* buf = dummy_buf_.get();
    switch (which) {
        case 0: buf = ple_emb_buf_.get(); break;
        case 1: buf = ple_key_n_buf_.get(); break;
        case 2: buf = ple_val_buf_.get(); break;
        case 3: buf = ple_q_n_buf_.get(); break;
        case 4: buf = ple_gated_buf_.get(); break;
        case 5: buf = ple_nc_buf_.get(); break;
        default: buf = streams_buf_.get(); break;
    }
    self->ctx_.download(*buf, out.data(), size_t(count) * 4);
    return out;
}

std::vector<uint32_t> Model::debug_read_ple_u32(int chunk, uint64_t word_off, uint32_t count) const {
    std::vector<uint32_t> out(count, 0);
    if (ple_ssd_ready_) {
        const uint8_t* src = ple_pack_mmap_->data + ple_chunk_file_off_[size_t(chunk)] + word_off * 4ull;
        std::memcpy(out.data(), src, size_t(count) * 4ull);
        return out;
    }
    Model* self = const_cast<Model*>(this);
    self->ctx_.download(*ple_table_bufs_[size_t(chunk)], out.data(), uint64_t(count) * 4ull, word_off * 4ull);
    return out;
}
} // namespace strixwin
