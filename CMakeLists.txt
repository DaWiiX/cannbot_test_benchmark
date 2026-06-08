cmake_minimum_required(VERSION 3.16)
project(cann_benchmark CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ===================== CANN 环境配置 =====================

if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME $ENV{ASCEND_HOME_PATH})
elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME $ENV{ASCEND_TOOLKIT_HOME})
else()
    set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
endif()

message(STATUS "ASCEND_HOME: ${ASCEND_HOME}")

set(CANN_INCLUDE_DIRS
    ${ASCEND_HOME}/include
    ${ASCEND_HOME}/opp/include
    ${ASCEND_HOME}/opp/built-in/op_impl/ai_core/tbe/op_api
)

set(CANN_LIBRARY_DIRS
    ${ASCEND_HOME}/lib64
)

# 查找所有需要的库
find_library(ACL_LIBRARY NAMES ascendcl PATHS ${CANN_LIBRARY_DIRS})
find_library(OPAPI_LIBRARY NAMES opapi PATHS ${CANN_LIBRARY_DIRS})
find_library(NNOPBASE_LIBRARY NAMES nnopbase PATHS ${CANN_LIBRARY_DIRS})

if(NOT ACL_LIBRARY)
    message(FATAL_ERROR "ascendcl library not found")
endif()
message(STATUS "Found ACL: ${ACL_LIBRARY}")
message(STATUS "Found OPAPI: ${OPAPI_LIBRARY}")
message(STATUS "Found NNOPBASE: ${NNOPBASE_LIBRARY}")

# ===================== 项目路径 =====================

set(PROJECT_BASE "$ENV{PROJECT_BASE}")
if(NOT PROJECT_BASE)
    # 默认指向本仓库的父目录，假设外部 vendor 项目（cannbot_test_claude_*）平级
    get_filename_component(PROJECT_BASE "${CMAKE_SOURCE_DIR}/.." ABSOLUTE)
endif()
message(STATUS "PROJECT_BASE: ${PROJECT_BASE} (override via env: PROJECT_BASE=/path/to/projects)")
set(V4FLASH_PATH "${PROJECT_BASE}/cannbot_test_claude_deepseek_v4flash/operators")
set(DEEPSEEK_PATH "${PROJECT_BASE}/cannbot_test_claude_deepseek/operators")
set(DEEPSEEK_GELU_PATH "${PROJECT_BASE}/cannbot_test_claude_deepseek_gelu/operators/gelu")
set(DEEPSEEK_SILU_PATH "${PROJECT_BASE}/cannbot_test_claude_deepseek_silu/operators/silu")
set(DEEPSEEK_LAYERNORM_PATH "${PROJECT_BASE}/cannbot_test_claude_deepseek_layernorm/operators/layer_norm")
set(DEEPSEEK_MATMUL_PATH "${PROJECT_BASE}/cannbot_test_claude_deepseek_matmul/operators/matmul")
set(DEEPSEEK_BATCHNORM_PATH "${PROJECT_BASE}/cannbot_test_claude_deepseek_batchnorm/operators/batch_norm")
set(DEEPSEEK_MATMUL_SOFTMAX_PATH "${PROJECT_BASE}/cannbot_test_claude_deepseek_matmul_softmax/operators/matmul_softmax")
set(GLM_PATH "${PROJECT_BASE}/cannbot_test_claude_glm/operators")
set(GLM_LAYERNORM_PATH "${PROJECT_BASE}/cannbot_test_claude_glm_layernorm/operators/layer_norm")
set(GLM_MATMUL_PATH "${PROJECT_BASE}/cannbot_test_claude_glm_matmul/operators/matmul")
set(GLM_BATCHNORM_PATH "${PROJECT_BASE}/cannbot_test_claude_glm_batchnorm/operators/batch_norm")
set(GLM_MATMUL_SOFTMAX_PATH "${PROJECT_BASE}/cannbot_test_claude_glm_matmul_softmax/operators/matmul_softmax")

# ===================== 公共头文件 =====================

set(PERF_COMMON_INCLUDE ${CMAKE_SOURCE_DIR}/include)

# ===================== 公共编译选项 =====================

set(COMMON_COMPILE_OPTIONS -std=c++17 -O2 -Wall)
set(COMMON_LINK_LIBRARIES
    ${ACL_LIBRARY}
    ${OPAPI_LIBRARY}
    ${ASCEND_HOME}/lib64/libnnopbase.so
)

# ===================== 构建函数 =====================

function(add_perf_binary OP_NAME OP_DIR)
    set(BIN_NAME perf_${OP_NAME})
    add_executable(${BIN_NAME} ${CMAKE_SOURCE_DIR}/src/perf_${OP_NAME}.cpp)
    target_include_directories(${BIN_NAME} PRIVATE
        ${PERF_COMMON_INCLUDE}
        ${CANN_INCLUDE_DIRS}
    )

    # 自定义算子库通过 dlopen 在运行时加载，不再编译期链接
    # 仅链接 CANN SDK 库 + dl（dlopen/dlsym/dlclose 需要）
    target_link_libraries(${BIN_NAME} PRIVATE
        ${COMMON_LINK_LIBRARIES}
        dl
    )
    message(STATUS "Configured: ${BIN_NAME} (custom API loaded via dlopen at runtime)")

    target_compile_options(${BIN_NAME} PRIVATE ${COMMON_COMPILE_OPTIONS})
endfunction()

# ===================== Gelu 性能测试 =====================

# 优先链接独立项目，其次链接多算子项目
if(EXISTS "${DEEPSEEK_GELU_PATH}")
    add_perf_binary(gelu ${DEEPSEEK_GELU_PATH})
elseif(EXISTS "${V4FLASH_PATH}/gelu")
    add_perf_binary(gelu ${V4FLASH_PATH}/gelu)
elseif(EXISTS "${GLM_PATH}/gelu")
    add_perf_binary(gelu ${GLM_PATH}/gelu)
endif()

# ===================== Silu 性能测试 =====================

if(EXISTS "${DEEPSEEK_SILU_PATH}")
    add_perf_binary(silu ${DEEPSEEK_SILU_PATH})
elseif(EXISTS "${V4FLASH_PATH}/silu")
    add_perf_binary(silu ${V4FLASH_PATH}/silu)
elseif(EXISTS "${GLM_PATH}/silu")
    add_perf_binary(silu ${GLM_PATH}/silu)
endif()

# ===================== LayerNorm 性能测试 =====================

if(EXISTS "${DEEPSEEK_LAYERNORM_PATH}")
    add_perf_binary(layer_norm ${DEEPSEEK_LAYERNORM_PATH})
elseif(EXISTS "${GLM_LAYERNORM_PATH}")
    add_perf_binary(layer_norm ${GLM_LAYERNORM_PATH})
endif()

# ===================== Matmul 性能测试 =====================

if(EXISTS "${DEEPSEEK_MATMUL_PATH}")
    add_perf_binary(matmul ${DEEPSEEK_MATMUL_PATH})
elseif(EXISTS "${GLM_MATMUL_PATH}")
    add_perf_binary(matmul ${GLM_MATMUL_PATH})
endif()

# ===================== BatchNorm 性能测试 =====================

if(EXISTS "${DEEPSEEK_BATCHNORM_PATH}")
    add_perf_binary(batch_norm ${DEEPSEEK_BATCHNORM_PATH})
elseif(EXISTS "${GLM_BATCHNORM_PATH}")
    add_perf_binary(batch_norm ${GLM_BATCHNORM_PATH})
endif()

# ===================== MatmulSoftmax 性能测试 =====================

if(EXISTS "${DEEPSEEK_MATMUL_SOFTMAX_PATH}")
    add_perf_binary(matmul_softmax ${DEEPSEEK_MATMUL_SOFTMAX_PATH})
elseif(EXISTS "${GLM_MATMUL_SOFTMAX_PATH}")
    add_perf_binary(matmul_softmax ${GLM_MATMUL_SOFTMAX_PATH})
endif()

# ===================== 精度验证工具 =====================

add_executable(verify_accuracy src/verify_accuracy.cpp)
target_include_directories(verify_accuracy PRIVATE
    ${PERF_COMMON_INCLUDE}
    ${CANN_INCLUDE_DIRS}
)
target_link_libraries(verify_accuracy PRIVATE
    ${COMMON_LINK_LIBRARIES}
)
target_compile_options(verify_accuracy PRIVATE ${COMMON_COMPILE_OPTIONS})
message(STATUS "Configured: verify_accuracy")

# ===================== 汇总 =====================

message(STATUS "")
message(STATUS "CANN Benchmark Configuration Summary")
message(STATUS "====================================")
message(STATUS "ASCEND_HOME: ${ASCEND_HOME}")
message(STATUS "ACL Library: ${ACL_LIBRARY}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "")
