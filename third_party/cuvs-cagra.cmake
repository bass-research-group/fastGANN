# CAGRA's graph builder, from the submodule third_party/cuvs (Apache-2.0): nearest-neighbor descent, then CAGRA's pruning.
# Compiles the two cuVS sources those need with src/preprocessing/graph/cagra_builder.cu, not the cuVS library. cuVS's
# own CMake files download what they build on, at the versions cuVS pins: RAFT, RMM, CCCL and their loggers. fastGANN's
# CMakeLists.txt copies this file to the build folder as a CMakeLists.txt of its own, so cuVS's CMake settings stay out
# of fastGANN's.
cmake_minimum_required(VERSION 4.0)

set(_fastgann ${PROJECT_SOURCE_DIR})
set(_cuvs ${_fastgann}/third_party/cuvs)
file(STRINGS ${_cuvs}/VERSION _cuvs_version)
# the release's tag, as its release branch moves
set(rapids-cmake-tag v${_cuvs_version})
set(rapids-cmake-checkout-tag v${_cuvs_version})
include(${_cuvs}/cmake/rapids_config.cmake)
include(rapids-cmake)
include(rapids-cpm)
include(rapids-export)
include(rapids-find)

project(fastgann_cagra LANGUAGES CXX CUDA)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
find_package(OpenMP REQUIRED)
rapids_cpm_init()
include(${rapids-cmake-dir}/cpm/cccl.cmake)
rapids_cpm_cccl()
# the loggers' spdlog, with its own formatter: RAPIDS asks for std::format, which GCC has from version 13. The static
# logger's CMake files need its install rules, though nothing here is installed
rapids_cpm_find(spdlog 1.14.1 GLOBAL_TARGETS spdlog::spdlog spdlog::spdlog_header_only CPM_ARGS
                GIT_REPOSITORY https://github.com/gabime/spdlog.git GIT_TAG v1.14.1 GIT_SHALLOW ON EXCLUDE_FROM_ALL ON
                OPTIONS "SPDLOG_INSTALL ON" "SPDLOG_USE_STD_FORMAT OFF")
set(CUVS_STATIC_RAPIDS_LIBRARIES ON)
set(BUILD_MNMG_TESTS OFF)
set(LIBRAFT_LOGGING_LEVEL WARN)
set(DETECT_CONDA_ENV OFF)
# RAPIDS's logger is a shared library unless the cache has BUILD_SHARED_LIBS, and an installed fastGANN would not find it
if(NOT DEFINED CACHE{BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
    set(_unset_shared ON)
endif()
include(${_cuvs}/cpp/cmake/thirdparty/get_raft.cmake)
if(_unset_shared)
    unset(BUILD_SHARED_LIBS CACHE)
endif()

add_library(fastgann_cagra STATIC ${_fastgann}/src/preprocessing/graph/cagra_builder.cu
                                  ${_cuvs}/cpp/src/neighbors/detail/cagra/graph_shared.cu
                                  ${_cuvs}/cpp/src/neighbors/nn_descent_index.cpp ${_cuvs}/cpp/src/core/omp_wrapper.cpp)
target_include_directories(fastgann_cagra PRIVATE ${_fastgann}/include ${_fastgann}/src)
target_include_directories(fastgann_cagra SYSTEM PRIVATE ${_cuvs}/cpp/include ${_cuvs}/cpp/src)
target_compile_definitions(fastgann_cagra PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM RAFT_HIDE_DEPRECATION_WARNINGS)
target_compile_options(fastgann_cagra PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-extended-lambda --expt-relaxed-constexpr -w -Xcompiler=-fopenmp,-w>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -fopenmp -w>)
target_link_libraries(fastgann_cagra PRIVATE raft::raft rmm::rmm)
