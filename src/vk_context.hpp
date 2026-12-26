#pragma once
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

namespace strixwin {

class VkContext;

class GpuBuffer {
public:
    GpuBuffer() = default;
    GpuBuffer(VkContext* ctx, VkDeviceSize size, VkMemoryPropertyFlags mem_flags, VkBufferUsageFlags usage);
    ~GpuBuffer();
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
    GpuBuffer(GpuBuffer&& o) noexcept;
    GpuBuffer& operator=(GpuBuffer&& o) noexcept;

    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;

private:
    friend class VkContext;
    VkContext* ctx_ = nullptr;
    void release();
};

struct BufferBinding {
    const GpuBuffer* buf = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize range = VK_WHOLE_SIZE;
};

class VkContext {
public:
    VkContext();
    ~VkContext();
    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    void init(bool enable_validation = false, int device_index = -1, bool use_device_local = true);

    std::shared_ptr<GpuBuffer> create_buffer(VkDeviceSize size, bool device_local = true,
                                             VkBufferUsageFlags extra_usage = 0, bool host_mapped = true);
    void print_memory_types() const;
    void dump_pipeline_info(const std::string& name);
    void upload(const GpuBuffer& dst, const void* src, VkDeviceSize bytes, VkDeviceSize dst_offset = 0);
    void download(const GpuBuffer& src, void* dst, VkDeviceSize bytes, VkDeviceSize src_offset = 0);
    void upload_bytes(const GpuBuffer& dst, const void* src, size_t bytes, size_t dst_offset = 0);
    void fill_zero(GpuBuffer& dst);

    void ensure_pipelines_and_sets();
    void precreate_pipelines();

    void record_dispatch(const char* pipeline_name, const void* push_data, uint32_t push_size,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         std::initializer_list<BufferBinding> bindings, bool barrier_after = true);
    void record_dispatch(const std::string& pipeline_name, const void* push_data, uint32_t push_size,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         std::initializer_list<BufferBinding> bindings, bool barrier_after = true);
    void record_dispatch(const char* pipeline_name, const void* push_data, uint32_t push_size,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         const std::vector<BufferBinding>& bindings, bool barrier_after = true);
    void record_dispatch(const std::string& pipeline_name, const void* push_data, uint32_t push_size,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         const std::vector<BufferBinding>& bindings, bool barrier_after = true);

    struct CopyRegion {
        const GpuBuffer* src = nullptr;
        const GpuBuffer* dst = nullptr;
        VkDeviceSize size = 0, src_off = 0, dst_off = 0;
    };
    void record_copy_batch(const std::vector<CopyRegion>& copies);

    void begin_commands();
    void submit();
    void wait();
    void submit_and_wait(bool add_barrier_after_batch = true);
    double last_gpu_submit_ms = 0.0;
    bool gpu_timestamps_enabled = false;
    bool cooperative_matrix_enabled = false;
    bool subgroup32_control = false;
    bool skip_redundant_binds = false;

    void run_simple(const std::string& pipeline_name, const void* push_data, uint32_t push_size,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    const std::vector<BufferBinding>& bindings);

    VkInstance instance() const { return instance_; }
    VkDevice device() const { return device_; }
    VkPhysicalDevice physical_device() const { return physical_device_; }
    VkQueue queue() const { return queue_; }
    VkCommandPool command_pool() const { return command_pool_; }
    VkPipelineLayout pipeline_layout() { ensure_pipelines_and_sets(); return pipeline_layout_; }

    uint64_t device_local_budget_bytes() const { return device_local_budget_; }
    const std::string& device_name() const { return device_name_; }
    VkPhysicalDeviceProperties properties() const { return props_; }

    void memory_barrier(VkAccessFlags src_access, VkAccessFlags dst_access);
    void trace_mark(const std::string& label);
    void trace_flush_print();

private:
    struct DescriptorCacheKey {
        VkBuffer buffers[16];
        VkDeviceSize offsets[16];
        VkDeviceSize ranges[16];
        bool operator==(const DescriptorCacheKey& o) const;
    };
    struct DescriptorKeyHash {
        size_t operator()(const DescriptorCacheKey& k) const;
    };

    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags flags) const;
    void create_buffer_raw(GpuBuffer* out, VkDeviceSize size, VkMemoryPropertyFlags flags, VkBufferUsageFlags usage);
    void immediate_command(std::function<void(VkCommandBuffer)> fn);
    struct StringHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
        size_t operator()(const std::string& s) const { return std::hash<std::string_view>{}(s); }
        size_t operator()(const char* s) const { return std::hash<std::string_view>{}(s ? std::string_view(s) : std::string_view()); }
    };

    VkPipeline get_pipeline(std::string_view name);
    VkDescriptorSet get_descriptor_set(const BufferBinding* bindings, uint32_t count);
    void record_dispatch_impl(const char* pipeline_name, const void* push_data, uint32_t push_size,
                              uint32_t gx, uint32_t gy, uint32_t gz,
                              const BufferBinding* bindings, uint32_t binding_count, bool barrier_after);

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkPhysicalDeviceProperties props_{};
    std::string device_name_;
    uint64_t device_local_budget_ = 0;

    bool prefer_host_mapped_ = true;
    bool initialized_ = false;
    bool in_command_ = false;
    bool submit_inflight_ = false;
    VkCommandBuffer current_cmd_ = VK_NULL_HANDLE;
    VkFence current_fence_ = VK_NULL_HANDLE;

    VkCommandPool upload_pool_ = VK_NULL_HANDLE;
    std::shared_ptr<GpuBuffer> staging_upload_;
    std::vector<std::shared_ptr<GpuBuffer>> staging_ring_;
    std::shared_ptr<GpuBuffer> staging_download_;

    VkDescriptorSetLayout ds_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    VkQueryPool trace_pool_ = VK_NULL_HANDLE;
    std::vector<std::string> trace_labels_;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;

    std::unordered_map<std::string, VkPipeline, StringHash, std::equal_to<>> pipelines_;
    std::unordered_map<DescriptorCacheKey, VkDescriptorSet, DescriptorKeyHash> ds_cache_;
    VkPipeline last_bound_pipe_ = VK_NULL_HANDLE;
    VkDescriptorSet last_bound_ds_ = VK_NULL_HANDLE;
};

} // namespace strixwin
