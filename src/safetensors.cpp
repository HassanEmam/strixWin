#include "safetensors.hpp"
#include "half.hpp"
#include "json.hpp"

#include <windows.h>

#include <cstring>
#include <filesystem>
#include <set>
#include <stdexcept>

namespace strixwin {

MappedFile::MappedFile(const std::string& path) {
    HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE)
        throw std::runtime_error("Cannot open model shard file: " + path + " (Win32 err " + std::to_string(GetLastError()) + ")");
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0) {
        CloseHandle(hFile);
        throw std::runtime_error("Cannot query size of file: " + path);
    }
    size = size_t(li.QuadPart);
    HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        throw std::runtime_error("CreateFileMapping failed for: " + path);
    }
    void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        throw std::runtime_error("MapViewOfFile failed for: " + path);
    }
    file_handle_ = hFile;
    mapping_handle_ = hMap;
    data = static_cast<const uint8_t*>(view);
}

void MappedFile::close_handles() {
    if (data) { UnmapViewOfFile(data); data = nullptr; }
    if (mapping_handle_) { CloseHandle(static_cast<HANDLE>(mapping_handle_)); mapping_handle_ = nullptr; }
    if (file_handle_) { CloseHandle(static_cast<HANDLE>(file_handle_)); file_handle_ = nullptr; }
}

MappedFile::~MappedFile() { close_handles(); }
MappedFile::MappedFile(MappedFile&& o) noexcept
    : data(o.data), size(o.size), file_handle_(o.file_handle_), mapping_handle_(o.mapping_handle_) {
    o.data = nullptr; o.file_handle_ = nullptr; o.mapping_handle_ = nullptr;
}
MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
    if (this != &o) {
        close_handles();
        data = o.data; size = o.size; file_handle_ = o.file_handle_; mapping_handle_ = o.mapping_handle_;
        o.data = nullptr; o.file_handle_ = nullptr; o.mapping_handle_ = nullptr;
    }
    return *this;
}

namespace {
uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}
} // namespace

SafeTensorsDir::SafeTensorsDir(const std::string& dir_path) : dir_(dir_path) {
    std::filesystem::path root(dir_path);
    std::string index_path = (root / "model.safetensors.index.json").string();
    std::set<std::string> shard_names;
    if (std::filesystem::exists(index_path)) {
        Json idx = parse_json_file(index_path);
        const Json& wm = idx.at("weight_map");
        for (const auto& kv : wm.obj) {
            shard_names.insert(kv.second.as_string());
            tensors_.emplace(kv.first, TensorView{});
        }
    } else {
        for (const auto& entry : std::filesystem::directory_iterator(root)) {
            if (entry.path().extension() == ".safetensors")
                shard_names.insert(entry.path().filename().string());
        }
    }

    std::unordered_map<std::string, std::string> name_to_shard;
    if (std::filesystem::exists(index_path)) {
        Json idx = parse_json_file(index_path);
        const Json& wm = idx.at("weight_map");
        for (const auto& kv : wm.obj) {
            tensors_.emplace(kv.first, TensorView{});
            name_to_shard.emplace(kv.first, kv.second.as_string());
        }
    }

    std::unordered_map<std::string, std::unordered_map<std::string, Json>> shard_headers;
    std::unordered_map<std::string, size_t> shard_data_base;

    for (const std::string& fn : shard_names) {
        auto mf = std::make_unique<MappedFile>((root / fn).string());
        uint64_t hlen = read_u64_le(mf->data);
        if (hlen > 100 * 1024 * 1024 || 8 + hlen > mf->size)
            throw std::runtime_error("Invalid safetensors header length in " + fn);
        std::string htext(reinterpret_cast<const char*>(mf->data + 8), size_t(hlen));
        Json hdr = parse_json(htext);
        size_t fi = files_.size();
        size_t data_base = 8 + size_t(hlen);
        files_.push_back(std::move(mf));

        auto& header_map = shard_headers[fn];
        for (auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            header_map.emplace(kv.first, std::move(kv.second));
            if (tensors_.find(kv.first) == tensors_.end() && !name_to_shard.empty()) continue;
            TensorView view;
            const Json& t = header_map.at(kv.first);
            view.dtype = t.at("dtype").as_string();
            view.shape = t.at("shape").to_i64_vec();
            const Json& offs = t.at("data_offsets");
            size_t b0 = size_t(offs.at(0).as_int());
            size_t b1 = size_t(offs.at(1).as_int());
            if (b1 < b0 || data_base + b1 > files_[fi]->size)
                throw std::runtime_error("Tensor data offsets out of range: " + kv.first);
            view.data = files_[fi]->data + data_base + b0;
            view.nbytes = b1 - b0;
            if (name_to_shard.empty()) {
                tensors_[kv.first] = view;
            } else {
                tensors_[kv.first] = view;
            }
        }
        shard_data_base[fn] = data_base;
    }
    for (const auto& kv : tensors_) {
        if (kv.second.data == nullptr)
            throw std::runtime_error("Index entry missing from shard header: " + kv.first);
    }
}

const TensorView& SafeTensorsDir::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Tensor not found in safetensors: " + name);
    return it->second;
}

std::vector<float> TensorView::to_f32() const {
    size_t n = numel();
    std::vector<float> out(n);
    if (dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(data);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_float(src[i]);
    } else if (dtype == "F16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(data);
        for (size_t i = 0; i < n; ++i) out[i] = half_to_float(src[i]);
    } else if (dtype == "F32") {
        std::memcpy(out.data(), data, n * 4);
    } else {
        throw std::runtime_error("Unsupported float tensor dtype: " + dtype);
    }
    return out;
}

std::vector<uint16_t> TensorView::to_u16_raw() const {
    std::vector<uint16_t> out(numel());
    if (dtype == "BF16" || dtype == "F16" || dtype == "I16") {
        std::memcpy(out.data(), data, out.size() * 2);
        return out;
    }
    if (dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(data);
        for (size_t i = 0; i < out.size(); ++i) out[i] = float_to_half(src[i]);
        return out;
    }
    throw std::runtime_error("Unsupported raw u16 dtype: " + dtype);
}

std::vector<int64_t> TensorView::to_i64() const {
    std::vector<int64_t> out(numel());
    if (dtype == "I64") {
        std::memcpy(out.data(), data, out.size() * 8);
        return out;
    }
    if (dtype == "I32") {
        const int32_t* src = reinterpret_cast<const int32_t*>(data);
        for (size_t i = 0; i < out.size(); ++i) out[i] = src[i];
        return out;
    }
    throw std::runtime_error("Unsupported integer dtype: " + dtype);
}

} // namespace strixwin
