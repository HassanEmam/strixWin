import ctypes
import struct

VK_STRUCTURE_TYPE_APPLICATION_INFO = 0
VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES = 51
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES = 53
VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR = 1000506000


class AppInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
        ("pApplicationName", ctypes.c_char_p), ("applicationVersion", ctypes.c_uint32),
        ("pEngineName", ctypes.c_char_p), ("engineVersion", ctypes.c_uint32),
        ("apiVersion", ctypes.c_uint32),
    ]


class InstCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
        ("pApplicationInfo", ctypes.c_void_p),
        ("enabledLayerCount", ctypes.c_uint32), ("ppEnabledLayerNames", ctypes.c_void_p),
        ("enabledExtensionCount", ctypes.c_uint32), ("ppEnabledExtensionNames", ctypes.c_void_p),
    ]


vk = ctypes.WinDLL(r"C:\Windows\System32\vulkan-1.dll")
vk.vkCreateInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
vk.vkEnumeratePhysicalDevices.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p)]
vk.vkGetPhysicalDeviceProperties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
vk.vkGetPhysicalDeviceFeatures2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
vk.vkEnumerateDeviceExtensionProperties.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
vk.vkGetInstanceProcAddr.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
vk.vkGetInstanceProcAddr.restype = ctypes.c_void_p

app = AppInfo(VK_STRUCTURE_TYPE_APPLICATION_INFO, None, b"probe", 1, b"probe", 1, (1 << 22) | (4 << 12))
ci = InstCreateInfo(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, None, 0, ctypes.cast(ctypes.byref(app), ctypes.c_void_p), 0, None, 0, None)
inst = ctypes.c_void_p()
assert vk.vkCreateInstance(ctypes.byref(ci), None, ctypes.byref(inst)) == 0

cnt = ctypes.c_uint32(0)
vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(cnt), None)
arr = (ctypes.c_void_p * cnt.value)()
vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(cnt), arr)
buf = (ctypes.c_ubyte * 4096)()
vk.vkGetPhysicalDeviceProperties(arr[0], buf)
name = bytes(buf[20:276]).split(b"\0")[0].decode()
print("device:", name)


class Limits(ctypes.Structure):
    _fields_ = [
        ("pre", ctypes.c_uint32 * 58),
        ("maxComputeSharedMemorySize", ctypes.c_uint32),
    ]


# Explicit offsets via sizeof of known prefix
class LimitsPrefix(ctypes.Structure):
    _fields_ = [
        ("a", ctypes.c_uint32 * 11), ("b", ctypes.c_uint64 * 2), ("c", ctypes.c_uint32 * 46),
    ]


# Use hardcoded offset from VkPhysicalDeviceLimits header layout: compute with ctypes struct of all fields
class FullLimits(ctypes.Structure):
    _fields_ = [
        ("u32_0_10", ctypes.c_uint32 * 11),
        ("u64_0_1", ctypes.c_uint64 * 2),
        ("u32_11_56", ctypes.c_uint32 * 46),
        ("maxComputeSharedMemorySize", ctypes.c_uint32),
        ("maxComputeWorkGroupCount", ctypes.c_uint32 * 3),
        ("maxComputeWorkGroupInvocations", ctypes.c_uint32),
        ("maxComputeWorkGroupSize", ctypes.c_uint32 * 3),
    ]


# Verify size: 11*4 + 16 + 46*4 = 44+16+184 = 244? maxComputeSharedMemorySize index in struct:
# maxImageDimension1D(0) ... maxVertexOutputComponents(36)? Count: indices 0..45 are 46 u32s then index 46 is maxComputeSharedMemorySize.
# Standard Vulkan header: index of maxComputeSharedMemorySize is 46? Let's print offset
print("limit offset of maxComputeSharedMemorySize:", FullLimits.maxComputeSharedMemorySize.offset)
fl = FullLimits.from_buffer_copy(bytes(buf[292:292 + ctypes.sizeof(FullLimits)]))
print("maxComputeSharedMemorySize KB:", fl.maxComputeSharedMemorySize // 1024, "invocations:", fl.maxComputeWorkGroupInvocations, "wgSize:", list(fl.maxComputeWorkGroupSize))

n_ext = ctypes.c_uint32(0)
vk.vkEnumerateDeviceExtensionProperties(arr[0], None, ctypes.byref(n_ext), None)
ebuf = (ctypes.c_ubyte * (260 * n_ext.value))()
vk.vkEnumerateDeviceExtensionProperties(arr[0], None, ctypes.byref(n_ext), ebuf)
exts = [bytes(ebuf[i * 260:i * 260 + 256]).split(b"\0")[0].decode() for i in range(n_ext.value)]
for e in ("VK_KHR_cooperative_matrix", "VK_KHR_subgroup_size_control", "VK_KHR_shader_integer_dot_product",
          "VK_EXT_shader_explicit_arithmetic_types_float16", "VK_EXT_shader_explicit_arithmetic_types",
          "VK_KHR_shader_float16_int8", "VK_EXT_shader_atomic_float", "VK_EXT_shader_image_load_store_lod"):
    print(f"ext {e}: {e in exts}")

# VkPhysicalDeviceFeatures2 chain with Vulkan12Features to check shaderFloat16
class F12(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("features", ctypes.c_uint32 * 41)]


class Feat2(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("features", ctypes.c_uint32 * 55)]


f12 = F12(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, None, (ctypes.c_uint32 * 41)())
f2 = Feat2(1000059000, ctypes.cast(ctypes.byref(f12), ctypes.c_void_p), (ctypes.c_uint32 * 55)())
# VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000
vk.vkGetPhysicalDeviceFeatures2(arr[0], ctypes.byref(f2))
names12 = [
    "samplerMirrorClampToEdge", "drawIndirectCount", "storageBuffer8BitAccess", "uniformAndStorageBuffer8BitAccess",
    "storagePushConstant8", "shaderBufferInt64Atomics", "shaderSharedInt64Atomics", "shaderFloat16",
    "shaderInt8", "descriptorIndexing", "shaderInputAttachmentArrayDynamicIndexing",
    "shaderUniformTexelBufferArrayDynamicIndexing", "shaderStorageTexelBufferArrayDynamicIndexing",
    "shaderUniformBufferArrayNonUniformIndexing", "shaderSampledImageArrayNonUniformIndexing",
    "shaderStorageBufferArrayNonUniformIndexing", "shaderStorageImageArrayNonUniformIndexing",
    "shaderInputAttachmentArrayNonUniformIndexing", "shaderUniformTexelBufferArrayNonUniformIndexing",
    "shaderStorageTexelBufferArrayNonUniformIndexing", "descriptorBindingUniformBufferUpdateAfterBind",
    "descriptorBindingSampledImageUpdateAfterBind", "descriptorBindingStorageImageUpdateAfterBind",
    "descriptorBindingStorageBufferUpdateAfterBind", "descriptorBindingUpdateUnusedWhilePending",
    "descriptorBindingPartiallyBound", "descriptorBindingVariableDescriptorCount",
    "runtimeDescriptorArray", "samplerFilterMinmax", "scalarBlockLayout",
    "imagelessFramebuffer", "uniformBufferStandardLayout", "shaderSubgroupExtendedTypes",
    "separateDepthStencilLayouts", "hostQueryReset", "timelineSemaphore", "bufferDeviceAddress",
    "bufferDeviceAddressCaptureReplay", "bufferDeviceAddressMultiDevice", "vulkanMemoryModel",
]
for idx, nm in enumerate(names12):
    if nm in ("shaderFloat16", "shaderInt8", "storageBuffer8BitAccess", "shaderStorageBufferArrayNonUniformIndexing", "runtimeDescriptorArray"):
        print(f"feature12 {nm}: {bool(f12.features[idx])}")
print("feature storageBuffer16BitAccess (f2 index 3):", bool(f2.features[3]))

# Cooperative matrix properties
addr = vk.vkGetInstanceProcAddr(inst, b"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")
if addr:
    fn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p)(addr)
    nc = ctypes.c_uint32(0)
    fn(arr[0], ctypes.byref(nc), None)
    sz = 56
    cbuf = (ctypes.c_ubyte * (sz * max(1, nc.value)))()
    for i in range(nc.value):
        struct.pack_into("<I", cbuf, i * sz, VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR)
    fn(arr[0], ctypes.byref(nc), cbuf)
    print("cooperative matrix configs:", nc.value)
    # SPIR-V ComponentTypeKHR values: float16=1? VK_COMPONENT_TYPE_FLOAT16_KHR=1000491002? print raw and find 16x16x16 combos
    seen = []
    for i in range(nc.value):
        base = i * sz
        vals = struct.unpack_from("<7I", cbuf, base + 16)
        # struct: sType(0..4), pad(4..8), pNext(8..16), MSize(16), NSize(20), KSize(24), AType(28), BType(32), CType(36), ResultType(40)
        seen.append(vals)
    for v in seen[:40]:
        print("  M,N,K:", v[:3], "types:", v[3:])
