#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strixwin {

class MappedFile {
public:
    explicit MappedFile(const std::string& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept;
    MappedFile& operator=(MappedFile&& o) noexcept;

    const uint8_t* data = nullptr;
    size_t size = 0;

private:
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
    void close_handles();
};

struct TensorView {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= size_t(d);
        return n;
    }
    std::vector<float> to_f32() const;
    std::vector<uint16_t> to_u16_raw() const;
    std::vector<int64_t> to_i64() const;
};

class SafeTensorsDir {
public:
    explicit SafeTensorsDir(const std::string& dir_path);
    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }
    const TensorView& get(const std::string& name) const;
    const TensorView* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    size_t size() const { return tensors_.size(); }
    const std::string& dir() const { return dir_; }

private:
    std::string dir_;
    std::vector<std::unique_ptr<MappedFile>> files_;
    std::unordered_map<std::string, TensorView> tensors_;
};

} // namespace strixwin
