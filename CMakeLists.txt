cmake_minimum_required(VERSION 3.25)
project(strixWin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT MSVC)
    message(FATAL_ERROR "strixWin currently builds with MSVC cl.exe on Windows (zero ROCm/HIP).")
endif()

add_compile_options(/W4 /wd4244 /wd4267 /wd4201 /EHsc /bigobj /utf-8)
add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)

set(VULKAN_SDK_DIR "$ENV{VK_SDK_PATH}")
if(NOT VULKAN_SDK_DIR)
    set(VULKAN_SDK_DIR "C:/VulkanSDK/1.4.357.0")
endif()
if(NOT EXISTS "${VULKAN_SDK_DIR}/Include/vulkan/vulkan.h")
    message(FATAL_ERROR "Vulkan SDK headers not found at ${VULKAN_SDK_DIR}")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(GLSLC_EXECUTABLE NAMES glslc glslc.exe HINTS "${VULKAN_SDK_DIR}/Bin" REQUIRED)

file(GLOB SHADER_FILES "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp")
set(SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/spv")
file(MAKE_DIRECTORY "${SPV_DIR}")
set(SPV_OUTPUTS "")
set(SHADER_NAMES "")
foreach(SRC IN LISTS SHADER_FILES)
    get_filename_component(NAME_WE "${SRC}" NAME_WE)
    list(APPEND SHADER_NAMES "${NAME_WE}")
    set(OUT_SPV "${SPV_DIR}/${NAME_WE}.spv")
    add_custom_command(
        OUTPUT "${OUT_SPV}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O -I"${CMAKE_CURRENT_SOURCE_DIR}/shaders" "${SRC}" -o "${OUT_SPV}"
        DEPENDS "${SRC}" ${CMAKE_CURRENT_SOURCE_DIR}/shaders/common.glsl ${CMAKE_CURRENT_SOURCE_DIR}/shaders/exl3_tables.glsl
        COMMENT "Compiling Vulkan shader ${NAME_WE}.comp -> SPIR-V"
        VERBATIM
    )
    list(APPEND SPV_OUTPUTS "${OUT_SPV}")
endforeach()

string(REPLACE ";" ";" SHADER_LIST_STR "${SHADER_NAMES}")
set(SHADERS_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/shaders_generated.hpp")
add_custom_command(
    OUTPUT "${SHADERS_HEADER}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.py"
        --spv-dir "${SPV_DIR}" --out "${SHADERS_HEADER}" "--shaders=${SHADER_NAMES}"
    DEPENDS ${SPV_OUTPUTS} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.py"
    COMMENT "Embedding SPIR-V binaries into C++ header"
    VERBATIM
)

add_custom_target(strixwin_shader_headers DEPENDS "${SHADERS_HEADER}")

add_library(strixwin_core STATIC
    src/json.cpp
    src/safetensors.cpp
    src/exl3.cpp
    src/tokenizer.cpp
    src/tool_parser.cpp
    src/vk_context.cpp
    src/model.cpp
    src/dflash2.cpp
    src/http_server.cpp
    "${SHADERS_HEADER}"
)
add_dependencies(strixwin_core strixwin_shader_headers)
target_include_directories(strixwin_core
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src" "${VULKAN_SDK_DIR}/Include" "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
target_link_libraries(strixwin_core PUBLIC "${VULKAN_SDK_DIR}/Lib/vulkan-1.lib" ws2_32)
# Never link ROCm, HIP, cuda, or amdhip64: Vulkan loader + Win32 sockets only.

add_executable(strixwin src/main.cpp)
target_link_libraries(strixwin PRIVATE strixwin_core)
target_include_directories(strixwin PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")

enable_testing()
add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE strixwin_core)
target_include_directories(test_core PRIVATE "${VULKAN_SDK_DIR}/Include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_test(NAME core_tests COMMAND test_core)

add_executable(test_gpu tests/test_gpu.cpp)
target_link_libraries(test_gpu PRIVATE strixwin_core)
target_include_directories(test_gpu PRIVATE "${VULKAN_SDK_DIR}/Include" "${CMAKE_CURRENT_BINARY_DIR}/generated")

add_executable(test_model tests/test_model.cpp)
target_link_libraries(test_model PRIVATE strixwin_core)
target_include_directories(test_model PRIVATE "${VULKAN_SDK_DIR}/Include" "${CMAKE_CURRENT_BINARY_DIR}/generated")

add_executable(test_ref tests/test_ref.cpp tests/cpu_ref.cpp)
target_compile_options(test_ref PRIVATE /arch:AVX2)
target_link_libraries(test_ref PRIVATE strixwin_core)
target_include_directories(test_ref PRIVATE "${VULKAN_SDK_DIR}/Include" "${CMAKE_CURRENT_BINARY_DIR}/generated")

add_executable(test_layers tests/test_layers.cpp)
target_link_libraries(test_layers PRIVATE strixwin_core)

add_executable(bench_kernels tests/bench_kernels.cpp)
target_link_libraries(bench_kernels PRIVATE strixwin_core)

add_executable(dump_logits tests/dump_logits.cpp)
target_link_libraries(dump_logits PRIVATE strixwin_core)

add_executable(test_mtp tests/test_mtp.cpp)
target_link_libraries(test_mtp PRIVATE strixwin_core)

add_executable(test_dflash2 tests/test_dflash2.cpp)
target_link_libraries(test_dflash2 PRIVATE strixwin_core)

add_executable(bench_weff tests/bench_weff.cpp)
target_link_libraries(bench_weff PRIVATE strixwin_core)

add_executable(bench_stages tests/bench_stages.cpp)
target_link_libraries(bench_stages PRIVATE strixwin_core)

add_executable(test_grouped tests/test_grouped.cpp)
target_link_libraries(test_grouped PRIVATE strixwin_core)

add_executable(test_decode_kernels tests/test_decode_kernels.cpp)
target_link_libraries(test_decode_kernels PRIVATE strixwin_core)

add_executable(test_ported_kernels tests/test_ported_kernels.cpp)
target_link_libraries(test_ported_kernels PRIVATE strixwin_core)

add_executable(bench_ported_kernels tests/bench_ported_kernels.cpp)
target_link_libraries(bench_ported_kernels PRIVATE strixwin_core)

add_executable(test_gemm_t64 tests/test_gemm_t64.cpp)
target_link_libraries(test_gemm_t64 PRIVATE strixwin_core)



add_executable(test_fast_decode tests/test_fast_decode.cpp)
target_link_libraries(test_fast_decode PRIVATE strixwin_core)


add_executable(test_pair_fusion tests/test_pair_fusion.cpp)
target_link_libraries(test_pair_fusion PRIVATE strixwin_core)



add_executable(ab_decode tests/ab_decode.cpp)
target_link_libraries(ab_decode PRIVATE strixwin_core)

add_executable(test_ple_stream tests/test_ple_stream.cpp)
target_link_libraries(test_ple_stream PRIVATE strixwin_core)

add_executable(test_wmma tests/test_wmma.cpp)
target_link_libraries(test_wmma PRIVATE strixwin_core)

add_executable(test_moe2 tests/test_moe2.cpp)
target_link_libraries(test_moe2 PRIVATE strixwin_core)

add_executable(bench_prefill tests/bench_prefill.cpp)
target_link_libraries(bench_prefill PRIVATE strixwin_core)

add_executable(test_attn_pf tests/test_attn_pf.cpp)
target_link_libraries(test_attn_pf PRIVATE strixwin_core)

add_executable(test_moe_e256 tests/test_moe_e256.cpp)
target_link_libraries(test_moe_e256 PRIVATE strixwin_core)

add_executable(test_gdn_chunk tests/test_gdn_chunk.cpp)
target_link_libraries(test_gdn_chunk PRIVATE strixwin_core)

add_executable(test_gdn_pair tests/test_gdn_pair.cpp)
target_link_libraries(test_gdn_pair PRIVATE strixwin_core)

add_executable(bench_dense_router tests/bench_dense_router.cpp)
target_link_libraries(bench_dense_router PRIVATE strixwin_core)

add_executable(bench_sampling tests/bench_sampling.cpp)
target_link_libraries(bench_sampling PRIVATE strixwin_core)
