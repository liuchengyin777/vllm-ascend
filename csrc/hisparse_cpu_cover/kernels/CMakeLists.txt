cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)
project(fused_scatter_sfa LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include")
set(VLLM_ASCEND_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../doc/vllm-ascend" CACHE PATH
    "Checkout of vllm-project/vllm-ascend v0.34.0rc1")
execute_process(COMMAND git -C "${VLLM_ASCEND_SRC}" rev-parse HEAD
    OUTPUT_VARIABLE ascend_commit OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT ascend_commit STREQUAL "f76408ca5744871adfe43a15a31a458d973b45fd")
    message(FATAL_ERROR "Set VLLM_ASCEND_SRC to the vllm-ascend v0.34.0rc1 checkout")
endif()
set(VLLM_ATTN_DIR "${VLLM_ASCEND_SRC}/csrc/attention")

set(CANN_SFA_DIR "$ENV{ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/sparse_flash_attention/op_kernel")

add_library(fused_sfa_bf16_obj OBJECT op_host/fused_scatter_sfa_bf16_host.asc)
set_target_properties(fused_sfa_bf16_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(fused_sfa_bf16_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_SFA_DIR}
    ${CANN_SFA_DIR}/../../common
    ${ACL_INCLUDE_DIR}
)
target_compile_options(fused_sfa_bf16_obj PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
    $<$<COMPILE_LANGUAGE:ASC>:--cce-auto-sync=off>
    $<$<COMPILE_LANGUAGE:ASC>:-Wno-deprecated-declarations>
)

add_library(fused_scatter_sfa SHARED
    op_host/fused_scatter_sfa_host.asc
    $<TARGET_OBJECTS:fused_sfa_bf16_obj>
)

target_link_libraries(fused_scatter_sfa PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
    ascendcl
)

target_include_directories(fused_scatter_sfa PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${VLLM_ATTN_DIR}/kv_quant_sparse_flash_attention_vllm/op_kernel
    ${VLLM_ATTN_DIR}/common/op_kernel
    ${VLLM_ASCEND_SRC}/csrc/utils/inc/kernel
    ${ACL_INCLUDE_DIR}
)

target_compile_options(fused_scatter_sfa PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
    $<$<COMPILE_LANGUAGE:ASC>:--cce-auto-sync=off>
    $<$<COMPILE_LANGUAGE:ASC>:-Wno-deprecated-declarations>
)
