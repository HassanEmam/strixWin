#include "vk_context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "shaders_generated.hpp"

namespace strixwin {

namespace {

void vk_check(VkResult r, const std::string& what) {
    if (r != VK_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed with VkResult=" + std::to_string(int(r)));
    }
}

} // namespace

GpuBuffer::GpuBuffer(VkContext* ctx, VkDeviceSize sz, VkMemoryPropertyFlags mem_flags, VkBufferUsageFlags usage)
    : size(sz), ctx_(ctx) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sz > 0 ? sz : 16;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(ctx_->device(), &bi, nullptr, &handle), "vkCreateBuffer");

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(ctx_->device(), handle, &mr);

    // Find matching memory type
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(ctx_->physical_device(), &mp);
    uint32_t mem_type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & mem_flags) == mem_flags) {
            mem_type = i;
            break;
        }
    }
    if (mem_type == UINT32_MAX) {
        vkDestroyBuffer(ctx_->device(), handle, nullptr);
        throw std::runtime_error("No memory type matches requested property flags for VkBuffer");
    }

    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mem_type;
    vk_check(vkAllocateMemory(ctx_->device(), &ai, nullptr, &memory), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(ctx_->device(), handle, memory, 0), "vkBindBufferMemory");

    size = bi.size;
    if (mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        vk_check(vkMapMemory(ctx_->device(), memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
    }
}

void GpuBuffer::release() {
    if (!ctx_) return;
    VkDevice dev = ctx_->device();
    if (mapped) { vkUnmapMemory(dev, memory); mapped = nullptr; }
    if (handle != VK_NULL_HANDLE) { vkDestroyBuffer(dev, handle, nullptr); handle = VK_NULL_HANDLE; }
    if (memory != VK_NULL_HANDLE) { vkFreeMemory(dev, memory, nullptr); memory = VK_NULL_HANDLE; }
    ctx_ = nullptr;
}

GpuBuffer::~GpuBuffer() { release(); }

GpuBuffer::GpuBuffer(GpuBuffer&& o) noexcept
    : handle(o.handle), memory(o.memory), size(o.size), mapped(o.mapped), ctx_(o.ctx_) {
    o.handle = VK_NULL_HANDLE; o.memory = VK_NULL_HANDLE; o.mapped = nullptr; o.ctx_ = nullptr;
}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& o) noexcept {
    if (this != &o) {
        release();
        handle = o.handle; memory = o.memory; size = o.size; mapped = o.mapped; ctx_ = o.ctx_;
        o.handle = VK_NULL_HANDLE; o.memory = VK_NULL_HANDLE; o.mapped = nullptr; o.ctx_ = nullptr;
    }
    return *this;
}

VkContext::VkContext() = default;

void VkContext::init(bool enable_validation, int device_index, bool use_device_local) {
    (void)use_device_local;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "strixWin";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "strixWin-vulkan";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> layers;
    if (enable_validation) layers.push_back("VK_LAYER_KHRONOS_validation");

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledLayerCount = uint32_t(layers.size());
    ici.ppEnabledLayerNames = layers.data();
    vk_check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

    uint32_t ndev = 0;
    vk_check(vkEnumeratePhysicalDevices(instance_, &ndev, nullptr), "vkEnumeratePhysicalDevices count");
    if (ndev == 0) throw std::runtime_error("No Vulkan physical devices found");
    std::vector<VkPhysicalDevice> devs(ndev);
    vk_check(vkEnumeratePhysicalDevices(instance_, &ndev, devs.data()), "vkEnumeratePhysicalDevices");

    physical_device_ = VK_NULL_HANDLE;
    int chosen = -1;
    uint64_t best_heap = 0;
    for (uint32_t i = 0; i < ndev; ++i) {
        if (device_index >= 0 && int(i) != device_index) continue;
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(devs[i], &p);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(devs[i], &mp);
        uint64_t dl_heap = 0;
        for (uint32_t h = 0; h < mp.memoryHeapCount; ++h)
            if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                dl_heap = std::max<uint64_t>(dl_heap, mp.memoryHeaps[h].size);
        if (dl_heap > best_heap || physical_device_ == VK_NULL_HANDLE) {
            best_heap = dl_heap;
            physical_device_ = devs[i];
            chosen = int(i);
        }
    }
    if (physical_device_ == VK_NULL_HANDLE)
        throw std::runtime_error("Requested Vulkan device index not found");
    (void)chosen;

    vkGetPhysicalDeviceProperties(physical_device_, &props_);
    device_name_ = props_.deviceName;
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mp);
    for (uint32_t h = 0; h < mp.memoryHeapCount; ++h)
        if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            device_local_budget_ += mp.memoryHeaps[h].size;

    // Pick a compute-capable queue family (prefer compute-only to avoid graphics contention).
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &nq, qprops.data());
    queue_family_ = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i) {
        if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            queue_family_ = i;
            break;
        }
    }
    if (queue_family_ == UINT32_MAX) {
        for (uint32_t i = 0; i < nq; ++i) {
            if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queue_family_ = i; break; }
        }
    }
    if (queue_family_ == UINT32_MAX) throw std::runtime_error("No Vulkan compute queue family");

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    f13.pNext = &cmf;
    vkGetPhysicalDeviceFeatures2(physical_device_, &f2);

    // Rebuild chain with only the features we enable set to VK_TRUE.
    VkPhysicalDeviceVulkan11Features want11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features want12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features want13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 want_f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    want11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
    want12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
    want12.shaderFloat16 = f12.shaderFloat16;
    want12.shaderInt8 = f12.shaderInt8;
    want12.shaderStorageBufferArrayNonUniformIndexing = f12.shaderStorageBufferArrayNonUniformIndexing;
    want12.descriptorIndexing = f12.descriptorIndexing;
    want12.runtimeDescriptorArray = f12.runtimeDescriptorArray;
    want13.subgroupSizeControl = f13.subgroupSizeControl;
    want13.computeFullSubgroups = f13.computeFullSubgroups;
    want_f2.pNext = &want11;
    want11.pNext = &want12;
    want12.pNext = &want13;

    std::vector<const char*> exts;
    auto has_ext = [&](const char* name) -> bool {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> list(ne);
        vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ne, list.data());
        for (const auto& e : list) if (std::strcmp(e.extensionName, name) == 0) return true;
        return false;
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR want_cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    if (has_ext("VK_KHR_cooperative_matrix")) {
        exts.push_back("VK_KHR_cooperative_matrix");
        if (cmf.cooperativeMatrix) {
            want_cm.cooperativeMatrix = VK_TRUE;
            want13.pNext = &want_cm;
            cooperative_matrix_enabled = true;
        }
    }
    if (has_ext("VK_KHR_shader_float16_int8")) exts.push_back("VK_KHR_shader_float16_int8");
    if (has_ext("VK_KHR_pipeline_executable_properties")) exts.push_back("VK_KHR_pipeline_executable_properties");

    VkPhysicalDeviceSubgroupSizeControlProperties ssp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceProperties2 pp_ss{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    pp_ss.pNext = &ssp;
    vkGetPhysicalDeviceProperties2(physical_device_, &pp_ss);
    subgroup32_control = want13.subgroupSizeControl && f13.computeFullSubgroups &&
                         (ssp.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                         ssp.minSubgroupSize <= 32u && ssp.maxSubgroupSize >= 32u;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &want_f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(exts.size());
    dci.ppEnabledExtensionNames = exts.data();
    vk_check(vkCreateDevice(physical_device_, &dci, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family_;
    vk_check(vkCreateCommandPool(device_, &cpci, nullptr, &command_pool_), "vkCreateCommandPool");
    vk_check(vkCreateCommandPool(device_, &cpci, nullptr, &upload_pool_), "vkCreateCommandPool upload");

    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    vk_check(vkCreatePipelineCache(device_, &pcci, nullptr, &pipeline_cache_), "vkCreatePipelineCache");

    initialized_ = true;
    std::cout << "[strixwin] Vulkan device: " << device_name_
              << " (driver " << props_.driverVersion << ", api " << VK_API_VERSION_MAJOR(props_.apiVersion)
              << "." << VK_API_VERSION_MINOR(props_.apiVersion) << "." << VK_API_VERSION_PATCH(props_.apiVersion)
              << "), device-local heap GB: " << (double(device_local_budget_) / 1e9) << "\n";
}

VkContext::~VkContext() {
    if (device_ != VK_NULL_HANDLE) vkDeviceWaitIdle(device_);
    if (device_ != VK_NULL_HANDLE && current_fence_ != VK_NULL_HANDLE) {
        vkDestroyFence(device_, current_fence_, nullptr);
        current_fence_ = VK_NULL_HANDLE;
    }
    if (device_ != VK_NULL_HANDLE && current_cmd_ != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(device_, command_pool_, 1, &current_cmd_);
        current_cmd_ = VK_NULL_HANDLE;
    }
    staging_upload_.reset();
    staging_ring_.clear();
    staging_download_.reset();
    if (device_ != VK_NULL_HANDLE) {
        for (auto& kv : pipelines_) if (kv.second) vkDestroyPipeline(device_, kv.second, nullptr);
        ds_cache_.clear();
        if (query_pool_) vkDestroyQueryPool(device_, query_pool_, nullptr);
        if (trace_pool_) vkDestroyQueryPool(device_, trace_pool_, nullptr);
        if (descriptor_pool_) vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
        if (pipeline_cache_) vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
        if (pipeline_layout_) vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
        if (ds_layout_) vkDestroyDescriptorSetLayout(device_, ds_layout_, nullptr);
        if (command_pool_) vkDestroyCommandPool(device_, command_pool_, nullptr);
        if (upload_pool_) vkDestroyCommandPool(device_, upload_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
    if (instance_) vkDestroyInstance(instance_, nullptr);
}

uint32_t VkContext::find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags flags) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags) return i;
    throw std::runtime_error("find_memory_type failed");
}

void VkContext::dump_pipeline_info(const std::string& name) {
    VkPipeline pipe = get_pipeline(name);
    auto get_props = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutablePropertiesKHR"));
    auto get_stats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableStatisticsKHR"));
    auto get_ir = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableInternalRepresentationsKHR"));
    std::printf("=== Pipeline stats: %s (ext fns %p %p %p) ===\n", name.c_str(), (void*)get_props, (void*)get_stats, (void*)get_ir);
    if (!get_props || !get_stats) { std::fflush(stdout); return; }
    VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    pi.pipeline = pipe;
    uint32_t ne = 0;
    if (get_props(device_, &pi, &ne, nullptr) != VK_SUCCESS || ne == 0) { std::printf("no exec props\n"); std::fflush(stdout); return; }
    std::vector<VkPipelineExecutablePropertiesKHR> props(ne);
    for (auto& p : props) { std::memset(&p, 0, sizeof(p)); p.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR; }
    get_props(device_, &pi, &ne, props.data());
    for (uint32_t e = 0; e < ne; ++e) {
        std::printf("  executable[%u]: %s stages=0x%x\n", e, props[e].name, props[e].stages);
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        ei.pipeline = pipe; ei.executableIndex = e;
        uint32_t ns = 0;
        get_stats(device_, &ei, &ns, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> stats(ns);
        for (auto& s : stats) { std::memset(&s, 0, sizeof(s)); s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR; }
        get_stats(device_, &ei, &ns, stats.data());
        for (const auto& s : stats) {
            std::printf("    stat %-32s fmt=%d int=%lld dbl=%f\n", s.name, int(s.format), (long long)s.value.i64, s.value.f64);
        }
        if (get_ir) {
            uint32_t ni = 0;
            get_ir(device_, &ei, &ni, nullptr);
            if (ni > 0) {
                std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(ni);
                for (auto& r : irs) { std::memset(&r, 0, sizeof(r)); r.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR; }
                get_ir(device_, &ei, &ni, irs.data());
                for (uint32_t i = 0; i < ni; ++i) {
                    irs[i].dataSize = 0; irs[i].pData = nullptr;
                    get_ir(device_, &ei, &ni, irs.data()); // sizes filled on two-call? pData null returns VK_INCOMPLETE but dataSize set
                }
                get_ir(device_, &ei, &ni, irs.data());
                std::vector<std::vector<char>> bufs(ni);
                std::vector<VkPipelineExecutableInternalRepresentationKHR> irs2(ni);
                for (auto& r : irs2) { std::memset(&r, 0, sizeof(r)); r.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR; }
                for (uint32_t i = 0; i < ni; ++i) {
                    bufs[i].resize(irs[i].dataSize + 1, 0);
                    irs2[i].dataSize = irs[i].dataSize;
                    irs2[i].pData = bufs[i].data();
                }
                get_ir(device_, &ei, &ni, irs2.data());
                for (uint32_t i = 0; i < ni; ++i) {
                    std::string fname = "pipe_" + name + "_" + std::to_string(i) + (irs2[i].isText ? ".txt" : ".bin");
                    FILE* f = fopen(fname.c_str(), "wb");
                    if (f) { fwrite(irs2[i].pData, 1, irs2[i].dataSize, f); fclose(f); }
                    std::printf("    ir[%u] %s isText=%d size=%zu -> %s\n", i, irs2[i].name, irs2[i].isText, irs2[i].dataSize, fname.c_str());
                }
            }
        }
    }
    std::fflush(stdout);
}

void VkContext::print_memory_types() const {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        uint32_t h = mp.memoryTypes[i].heapIndex;
        std::printf("memType[%u]: flags=0x%x heap=%u heapSize=%.2fGB\n", i, mp.memoryTypes[i].propertyFlags, h, double(mp.memoryHeaps[h].size) / 1e9);
    }
    std::fflush(stdout);
}

void VkContext::create_buffer_raw(GpuBuffer* out, VkDeviceSize size, VkMemoryPropertyFlags flags, VkBufferUsageFlags usage) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = std::max<VkDeviceSize>(size, 16);
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(device_, &bi, nullptr, &out->handle), "vkCreateBuffer");
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(device_, out->handle, &mr);
    uint32_t mt = UINT32_MAX;
    if (out->size != 0 && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
        // mt left to fallback below when preferring pure device-local memory
    }
    if (mt == UINT32_MAX && prefer_host_mapped_ && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
        // Prefer directly host-mappable device-local memory (unified-memory carveout) when available.
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(physical_device_, &mp);
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) { mt = i; break; }
    }
    if (mt == UINT32_MAX) mt = find_memory_type(mr.memoryTypeBits, flags);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mt;
    vk_check(vkAllocateMemory(device_, &ai, nullptr, &out->memory), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(device_, out->handle, out->memory, 0), "vkBindBufferMemory");
    out->size = size;
    if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        vk_check(vkMapMemory(device_, out->memory, 0, VK_WHOLE_SIZE, 0, &out->mapped), "vkMapMemory");
}

std::shared_ptr<GpuBuffer> VkContext::create_buffer(VkDeviceSize size, bool device_local,
                                                   VkBufferUsageFlags extra_usage, bool host_mapped) {
    bool prev_hm = prefer_host_mapped_;
    prefer_host_mapped_ = host_mapped;
    auto b = std::make_shared<GpuBuffer>();
    b->ctx_ = this;
    VkMemoryPropertyFlags mf = device_local
        ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra_usage;
    create_buffer_raw(b.get(), size, mf, usage);
    if (!device_local && b->mapped) std::memset(b->mapped, 0, size_t(size));
    prefer_host_mapped_ = prev_hm;
    return b;
}

void VkContext::immediate_command(std::function<void(VkCommandBuffer)> fn) {
    VkCommandBuffer cmd;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = upload_pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(device_, &ai, &cmd), "vkAllocateCommandBuffers");

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    fn(cmd);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    vk_check(vkCreateFence(device_, &fci, nullptr, &fence), "vkCreateFence");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk_check(vkQueueSubmit(queue_, 1, &si, fence), "vkQueueSubmit");
    VkResult r = vkWaitForFences(device_, 1, &fence, VK_TRUE, uint64_t(60) * 1000 * 1000 * 1000);
    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, upload_pool_, 1, &cmd);
    if (r == VK_TIMEOUT) throw std::runtime_error("Vulkan command timed out after 60s");
    vk_check(r, "vkWaitForFences(upload)");
}

void VkContext::upload(const GpuBuffer& dst, const void* src, VkDeviceSize bytes, VkDeviceSize dst_offset) {
    if (bytes == 0) return;
    if (dst_offset + bytes > dst.size) throw std::runtime_error("Buffer upload out of bounds");
    if (dst.mapped) {
        std::memcpy(static_cast<uint8_t*>(dst.mapped) + dst_offset, src, size_t(bytes));
        return;
    }
    // Ring-buffered staging uploads: 8 staging slots of 64 MB, one command buffer + fence per 8 chunks.
    const VkDeviceSize CHUNK = 64ull * 1024 * 1024;
    const int RING = 8;
    if (staging_ring_.size() != RING) {
        staging_ring_.clear();
        for (int i = 0; i < RING; ++i) staging_ring_.push_back(create_buffer(CHUNK, false));
    }
    const uint8_t* src_b = static_cast<const uint8_t*>(src);
    for (VkDeviceSize batch_base = 0; batch_base < bytes; batch_base += CHUNK * RING) {
        int nslots = 0;
        for (int slot = 0; slot < RING; ++slot) {
            VkDeviceSize off = batch_base + VkDeviceSize(slot) * CHUNK;
            if (off >= bytes) break;
            VkDeviceSize n = std::min(CHUNK, bytes - off);
            std::memcpy(staging_ring_[size_t(slot)]->mapped, src_b + off, size_t(n));
            nslots++;
        }
        std::vector<VkBufferCopy> sw_copies(static_cast<size_t>(nslots));
        std::vector<VkBuffer> sw_src_handles(static_cast<size_t>(nslots)), sw_dst_handles(static_cast<size_t>(nslots));
        for (int slot = 0; slot < nslots; ++slot) {
            VkDeviceSize off = batch_base + VkDeviceSize(slot) * CHUNK;
            sw_copies[size_t(slot)] = {0, dst_offset + off, std::min(CHUNK, bytes - off)};
            sw_src_handles[size_t(slot)] = staging_ring_[size_t(slot)]->handle;
            sw_dst_handles[size_t(slot)] = dst.handle;
        }
        immediate_command([sw_copies, sw_src_handles, sw_dst_handles](VkCommandBuffer cmd) {
            size_t cnt = sw_copies.size();
            for (size_t i = 0; i < cnt; ++i) {
                VkBufferCopy cp = sw_copies[i];
                vkCmdCopyBuffer(cmd, sw_src_handles[i], sw_dst_handles[i], 1, &cp);
            }
        });
    }
}

void VkContext::upload_bytes(const GpuBuffer& dst, const void* src, size_t bytes, size_t dst_offset) {
    upload(dst, src, bytes, dst_offset);
}

void VkContext::fill_zero(GpuBuffer& dst) {
    VkBuffer h = dst.handle;
    immediate_command([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, h, 0, VK_WHOLE_SIZE, 0u);
    });
}

void VkContext::download(const GpuBuffer& src, void* dst, VkDeviceSize bytes, VkDeviceSize src_offset) {
    if (bytes == 0) return;
    if (src_offset + bytes > src.size) throw std::runtime_error("Buffer download out of bounds");
    if (src.mapped) {
        std::memcpy(dst, static_cast<const uint8_t*>(src.mapped) + src_offset, size_t(bytes));
        return;
    }
    const VkDeviceSize CHUNK = 64ull * 1024 * 1024;
    uint8_t* dst_b = static_cast<uint8_t*>(dst);
    for (VkDeviceSize done = 0; done < bytes; done += CHUNK) {
        VkDeviceSize n = std::min(CHUNK, bytes - done);
        if (!staging_download_ || staging_download_->size < n)
            staging_download_ = create_buffer(n, false, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        VkBuffer src_handle = src.handle;
        VkBuffer dst_handle = staging_download_->handle;
        VkDeviceSize soff = src_offset + done;
        immediate_command([&](VkCommandBuffer cmd) {
            VkBufferMemoryBarrier bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            bmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            bmb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmb.buffer = src_handle;
            bmb.offset = soff;
            bmb.size = n;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 1, &bmb, 0, nullptr);
            VkBufferCopy copy{soff, 0, n};
            vkCmdCopyBuffer(cmd, src_handle, dst_handle, 1, &copy);
        });
        std::memcpy(dst_b + done, staging_download_->mapped, size_t(n));
    }
}

void VkContext::memory_barrier(VkAccessFlags src_access, VkAccessFlags dst_access) {
    if (!in_command_) return;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(current_cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkContext::ensure_pipelines_and_sets() {
    if (ds_layout_ != VK_NULL_HANDLE) return;

    VkDescriptorSetLayoutBinding bindings[16]{};
    for (uint32_t i = 0; i < 16; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl.bindingCount = 16;
    dsl.pBindings = bindings;
    vk_check(vkCreateDescriptorSetLayout(device_, &dsl, nullptr, &ds_layout_), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 256;

    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &ds_layout_;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &pcr;
    vk_check(vkCreatePipelineLayout(device_, &pl, nullptr, &pipeline_layout_), "vkCreatePipelineLayout");

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16u * 32768u};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 32768;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    vk_check(vkCreateDescriptorPool(device_, &dpci, nullptr, &descriptor_pool_), "vkCreateDescriptorPool");
}

VkPipeline VkContext::get_pipeline(std::string_view name) {
    auto it = pipelines_.find(name);
    if (it != pipelines_.end()) return it->second;
    ensure_pipelines_and_sets();

    const shaders::ShaderBlob* blob = nullptr;
    for (size_t i = 0; i < shaders::kNumShaders; ++i)
        if (name == shaders::kAllShaders[i].name) { blob = &shaders::kAllShaders[i]; break; }
    if (!blob) throw std::runtime_error("Shader not found in embedded SPIR-V list: " + std::string(name));

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = blob->byte_size;
    smci.pCode = blob->words;
    VkShaderModule sm = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(device_, &smci, nullptr, &sm), "vkCreateShaderModule(" + std::string(name) + ")");

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pipeline_layout_;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_ss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    if (subgroup32_control &&
        (name.rfind("wgemm_wmma", 0) == 0 || name.rfind("moe_group_wmma", 0) == 0 ||
         name.rfind("moe_wmma2", 0) == 0 || name.rfind("moe_wmma5", 0) == 0 ||
         name.rfind("attn_qsa_pf", 0) == 0 || name.rfind("attn_qsa_gqa", 0) == 0 ||
         name.rfind("qsa_pf_expand", 0) == 0 || name.rfind("gdn_chunk", 0) == 0)) {
        req_ss.requiredSubgroupSize = 32u;
        cpci.stage.pNext = &req_ss;
        cpci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = vkCreateComputePipelines(device_, pipeline_cache_, 1, &cpci, nullptr, &pipe);
    vkDestroyShaderModule(device_, sm, nullptr);
    if (r != VK_SUCCESS)
        throw std::runtime_error("vkCreateComputePipelines failed for " + std::string(name) + " VkResult=" + std::to_string(int(r)));
    pipelines_.emplace(std::string(name), pipe);
    return pipe;
}

void VkContext::precreate_pipelines() {
    ensure_pipelines_and_sets();
    for (size_t i = 0; i < shaders::kNumShaders; ++i)
        get_pipeline(shaders::kAllShaders[i].name);
}

bool VkContext::DescriptorCacheKey::operator==(const DescriptorCacheKey& o) const {
    for (int i = 0; i < 16; ++i) {
        if (buffers[i] != o.buffers[i] || offsets[i] != o.offsets[i] || ranges[i] != o.ranges[i]) return false;
    }
    return true;
}

size_t VkContext::DescriptorKeyHash::operator()(const DescriptorCacheKey& k) const {
    size_t h = 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < 16; ++i) {
        auto mix = [&](uint64_t v) {
            v ^= v >> 30; v *= 0xbf58476d1ce4e5b9ull;
            v ^= v >> 27; v *= 0x94d049bb133111ebull;
            v ^= v >> 31;
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        };
        mix(uint64_t(k.buffers[i]));
        mix(uint64_t(k.offsets[i]));
        mix(uint64_t(k.ranges[i]));
    }
    return h;
}

VkDescriptorSet VkContext::get_descriptor_set(const BufferBinding* bindings, uint32_t count) {
    ensure_pipelines_and_sets();
    if (!bindings || count == 0 || count > 16)
        throw std::runtime_error("bindings size must be in 1..16");

    DescriptorCacheKey key{};
    VkDescriptorBufferInfo infos[16]{};
    for (uint32_t i = 0; i < 16; ++i) {
        const BufferBinding& b = bindings[std::min(i, count - 1u)];
        VkDeviceSize off = b.offset;
        VkDeviceSize range = b.range == VK_WHOLE_SIZE ? (b.buf->size - off) : b.range;
        key.buffers[i] = b.buf->handle;
        key.offsets[i] = off;
        key.ranges[i] = range;
        infos[i].buffer = b.buf->handle;
        infos[i].offset = off;
        infos[i].range = range;
    }
    auto it = ds_cache_.find(key);
    if (it != ds_cache_.end()) return it->second;

    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = descriptor_pool_;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &ds_layout_;
    VkDescriptorSet set = VK_NULL_HANDLE;
    vk_check(vkAllocateDescriptorSets(device_, &dai, &set), "vkAllocateDescriptorSets");

    VkWriteDescriptorSet writes[16]{};
    for (uint32_t i = 0; i < 16; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, 16, writes, 0, nullptr);
    ds_cache_[key] = set;
    return set;
}

void VkContext::begin_commands() {
    if (in_command_) throw std::runtime_error("begin_commands called while already recording");
    if (submit_inflight_) throw std::runtime_error("begin_commands called while a submit is still in flight");
    if (current_cmd_ == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = command_pool_;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(device_, &ai, &current_cmd_), "vkAllocateCommandBuffers");
    } else {
        vk_check(vkResetCommandBuffer(current_cmd_, 0), "vkResetCommandBuffer");
    }

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(current_cmd_, &bi), "vkBeginCommandBuffer");
    if (gpu_timestamps_enabled) {
        if (query_pool_ == VK_NULL_HANDLE) {
            VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qci.queryCount = 2;
            vk_check(vkCreateQueryPool(device_, &qci, nullptr, &query_pool_), "vkCreateQueryPool");
        }
        vkCmdResetQueryPool(current_cmd_, query_pool_, 0, 2);
        vkCmdWriteTimestamp(current_cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0);
    }

    if (current_fence_ == VK_NULL_HANDLE) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vk_check(vkCreateFence(device_, &fci, nullptr, &current_fence_), "vkCreateFence");
    } else {
        vk_check(vkResetFences(device_, 1, &current_fence_), "vkResetFences");
    }
    last_bound_pipe_ = VK_NULL_HANDLE;
    last_bound_ds_ = VK_NULL_HANDLE;
    in_command_ = true;
}

void VkContext::record_dispatch(const char* pipeline_name, const void* push_data, uint32_t push_size,
                                uint32_t gx, uint32_t gy, uint32_t gz,
                                std::initializer_list<BufferBinding> bindings, bool barrier_after) {
    record_dispatch_impl(pipeline_name, push_data, push_size, gx, gy, gz, bindings.begin(),
                         uint32_t(bindings.size()), barrier_after);
}

void VkContext::record_dispatch(const std::string& pipeline_name, const void* push_data, uint32_t push_size,
                                uint32_t gx, uint32_t gy, uint32_t gz,
                                std::initializer_list<BufferBinding> bindings, bool barrier_after) {
    record_dispatch_impl(pipeline_name.c_str(), push_data, push_size, gx, gy, gz, bindings.begin(),
                         uint32_t(bindings.size()), barrier_after);
}

void VkContext::record_dispatch(const char* pipeline_name, const void* push_data, uint32_t push_size,
                                uint32_t gx, uint32_t gy, uint32_t gz,
                                const std::vector<BufferBinding>& bindings, bool barrier_after) {
    record_dispatch_impl(pipeline_name, push_data, push_size, gx, gy, gz, bindings.data(),
                         uint32_t(bindings.size()), barrier_after);
}

void VkContext::record_dispatch(const std::string& pipeline_name, const void* push_data, uint32_t push_size,
                                uint32_t gx, uint32_t gy, uint32_t gz,
                                const std::vector<BufferBinding>& bindings, bool barrier_after) {
    record_dispatch_impl(pipeline_name.c_str(), push_data, push_size, gx, gy, gz, bindings.data(),
                         uint32_t(bindings.size()), barrier_after);
}

void VkContext::record_dispatch_impl(const char* pipeline_name, const void* push_data, uint32_t push_size,
                                     uint32_t gx, uint32_t gy, uint32_t gz,
                                     const BufferBinding* bindings, uint32_t binding_count, bool barrier_after) {
    if (!in_command_) throw std::runtime_error("record_dispatch outside begin_commands/submit_and_wait");
    if (push_size > 256 || (push_size % 4) != 0)
        throw std::runtime_error("push_size invalid: " + std::to_string(push_size));
    if (gx == 0 || gy == 0 || gz == 0) return;

    VkPipeline pipe = get_pipeline(pipeline_name);
    VkDescriptorSet ds = get_descriptor_set(bindings, binding_count);
    if (!skip_redundant_binds || pipe != last_bound_pipe_) {
        vkCmdBindPipeline(current_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        last_bound_pipe_ = pipe;
    }
    if (!skip_redundant_binds || ds != last_bound_ds_) {
        vkCmdBindDescriptorSets(current_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0, 1, &ds, 0, nullptr);
        last_bound_ds_ = ds;
    }
    if (push_size > 0) vkCmdPushConstants(current_cmd_, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
    vkCmdDispatch(current_cmd_, gx, gy, gz);

    if (barrier_after) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(current_cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
}

void VkContext::record_copy_batch(const std::vector<CopyRegion>& copies) {
    if (copies.empty()) return;
    if (!in_command_) throw std::runtime_error("record_copy_batch outside command buffer");
    for (const auto& c : copies) {
        if (c.size == 0) continue;
        VkBufferCopy region{c.src_off, c.dst_off, c.size};
        vkCmdCopyBuffer(current_cmd_, c.src->handle, c.dst->handle, 1, &region);
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(current_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkContext::submit() {
    if (!in_command_) throw std::runtime_error("submit called without begin_commands");
    if (submit_inflight_) throw std::runtime_error("submit called while a submit is still in flight");
    if (gpu_timestamps_enabled && query_pool_ != VK_NULL_HANDLE)
        vkCmdWriteTimestamp(current_cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1);
    vk_check(vkEndCommandBuffer(current_cmd_), "vkEndCommandBuffer");

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &current_cmd_;
    vk_check(vkQueueSubmit(queue_, 1, &si, current_fence_), "vkQueueSubmit");
    in_command_ = false;
    submit_inflight_ = true;
}

void VkContext::wait() {
    if (!submit_inflight_) throw std::runtime_error("wait called without an in-flight submit");
    VkResult r = vkWaitForFences(device_, 1, &current_fence_, VK_TRUE, uint64_t(60) * 1000 * 1000 * 1000);
    if (r == VK_TIMEOUT) throw std::runtime_error("Compute command buffer timed out after 60s");
    vk_check(r, "vkWaitForFences(compute)");
    if (gpu_timestamps_enabled && query_pool_ != VK_NULL_HANDLE) {
        uint64_t ts[2] = {0, 0};
        VkResult qr = vkGetQueryPoolResults(device_, query_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (qr == VK_SUCCESS)
            last_gpu_submit_ms = double(ts[1] - ts[0]) * double(props_.limits.timestampPeriod) / 1e6;
    }
    submit_inflight_ = false;
}

void VkContext::submit_and_wait(bool add_barrier_after_batch) {
    (void)add_barrier_after_batch;
    if (!in_command_) throw std::runtime_error("submit_and_wait called without begin_commands");
    submit();
    wait();
}

void VkContext::trace_mark(const std::string& label) {
    if (!in_command_) return;
    if (trace_pool_ == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = 4096;
        vk_check(vkCreateQueryPool(device_, &qci, nullptr, &trace_pool_), "vkCreateQueryPool trace");
    }
    if (trace_labels_.empty()) {
        vkCmdResetQueryPool(current_cmd_, trace_pool_, 0, 4096);
        trace_labels_.push_back("__start__");
        vkCmdWriteTimestamp(current_cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, trace_pool_, 0);
    }
    if (trace_labels_.size() >= 4096) return;
    uint32_t idx = uint32_t(trace_labels_.size());
    trace_labels_.push_back(label);
    vkCmdWriteTimestamp(current_cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, trace_pool_, idx);
}

void VkContext::trace_flush_print() {
    if (trace_labels_.empty() || trace_pool_ == VK_NULL_HANDLE) return;
    std::vector<uint64_t> ts(trace_labels_.size(), 0);
    vkGetQueryPoolResults(device_, trace_pool_, 0, uint32_t(ts.size()), ts.size() * 8, ts.data(), 8,
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    double period = double(props_.limits.timestampPeriod) / 1e6;
    double total = double(ts.back() - ts[0]) * period;
    std::unordered_map<std::string, double> by_label;
    std::vector<std::pair<std::string, double>> first_block;
    for (size_t i = 1; i < trace_labels_.size(); ++i) {
        double ms = double(ts[i] - ts[i - 1]) * period;
        by_label[trace_labels_[i]] += ms;
        if (i < 40) first_block.push_back({trace_labels_[i], ms});
    }
    std::vector<std::pair<std::string, double>> sums(by_label.begin(), by_label.end());
    std::sort(sums.begin(), sums.end(), [](auto& a, auto& b) { return a.second > b.second; });
    std::printf("[trace] total span %.3f ms; aggregated by section:\n", total);
    for (const auto& s : sums) std::printf("  %8.3f ms  %s\n", s.second, s.first.c_str());
    std::printf("[trace] first 40 marks timeline:\n");
    for (const auto& s : first_block) std::printf("  %8.3f ms  %s\n", s.second, s.first.c_str());
    std::fflush(stdout);
    trace_labels_.clear();
}

void VkContext::run_simple(const std::string& pipeline_name, const void* push_data, uint32_t push_size,
                           uint32_t gx, uint32_t gy, uint32_t gz,
                           const std::vector<BufferBinding>& bindings) {
    begin_commands();
    record_dispatch(pipeline_name.c_str(), push_data, push_size, gx, gy, gz, bindings);
    submit_and_wait();
}

} // namespace strixwin
