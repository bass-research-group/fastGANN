cmake_minimum_required(VERSION 3.24)
# GPU architecture of the machine that builds, unless given, e.g. -DCMAKE_CUDA_ARCHITECTURES=89; set before project(),
# which otherwise stores nvcc's own default
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(fastGANN LANGUAGES CXX CUDA)
# native spelled out as the GPUs CMake found, so the flags name them; the search kernels need compute capability 8.0+
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
    if(NOT CMAKE_CUDA_ARCHITECTURES_NATIVE)
        message(FATAL_ERROR "No GPU found to build for")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
endif()
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX MATCH "^[0-9]+" _cc "${_arch}")
    if(_cc STREQUAL "" OR _cc LESS 80)
        message(FATAL_ERROR "CUDA architecture '${_arch}' (of '${CMAKE_CUDA_ARCHITECTURES}'): fastGANN needs compute "
                            "capability 8.0 or newer; give the GPU's, e.g. -DCMAKE_CUDA_ARCHITECTURES=89")
    endif()
endforeach()
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# the shared CUDA runtime, as the library links CUDA::cudart: one runtime per process
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
# the CUDA libraries of the toolkit whose nvcc compiles, not of another CUDA installed next to it (e.g. a distribution's
# in /usr/lib), which CMake 4 may find first
get_filename_component(_nvcc_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
get_filename_component(_nvcc_root "${_nvcc_bin}" DIRECTORY)
if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT})
    set(CUDAToolkit_ROOT "${_nvcc_root}")
endif()
find_package(CUDAToolkit REQUIRED)
get_filename_component(_nvcc_root "${_nvcc_root}" REALPATH)
foreach(_lib CUDA::cudart CUDA::curand)
    get_target_property(_path ${_lib} IMPORTED_LOCATION)
    get_filename_component(_path "${_path}" REALPATH)
    string(FIND "${_path}" "${_nvcc_root}/" _at)
    if(NOT _at EQUAL 0)
        message(FATAL_ERROR "${_lib} is ${_path}, not from the CUDA Toolkit of ${CMAKE_CUDA_COMPILER} (${_nvcc_root}); "
                            "give -DCUDAToolkit_ROOT=${_nvcc_root}")
    endif()
endforeach()

# ── The library: the C++ API of include/fastgann/fastgann.hpp, implemented in src/: api/ the public functions,
# index/ the indexes (one shard's for the GPU search and its search, and the CPU search's three), cpu_search/ the CPU
# beam search and its scorers, preprocessing/ the graph, codebook and cache-rank builders, io/ the files
# preprocessing writes and search reads, and the internal headers of each subsystem. Users see include/ only. Its build
# flags and OpenMP reach every target that links it ──
add_library(fastgann STATIC src/api/index.cu src/api/cpu_index.cpp src/api/build.cpp src/api/files.cpp src/index/qg.cu
                            src/preprocessing/graph/symphonyqg_builder.cpp src/preprocessing/codebook/codebook.cpp
                            src/preprocessing/codebook/opq.cpp src/preprocessing/codebook/edge_codes.cpp)
target_include_directories(fastgann PUBLIC ${PROJECT_SOURCE_DIR}/include PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_options(fastgann PUBLIC
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=-fopenmp>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -fopenmp>)
target_link_libraries(fastgann PUBLIC CUDA::cudart gomp PRIVATE CUDA::curand)
# OPQ training takes an SVD and matrix products from LAPACK and BLAS; without them OPQ codebooks do not build, but load.
# Unless BLA_VENDOR is given: OpenBLAS, then MKL's sequential layer, then any. Refused: MKL's Intel-threaded layer, which
# needs Intel's OpenMP runtime beside GCC's and then returns garbage, and 64-bit-integer (ILP64) interfaces
if(DEFINED BLA_VENDOR)
    find_package(LAPACK)
else()
    foreach(BLA_VENDOR OpenBLAS Intel10_64lp_seq All)
        find_package(LAPACK QUIET)
        if(LAPACK_FOUND)
            message(STATUS "LAPACK for OPQ (${BLA_VENDOR}): ${LAPACK_LIBRARIES}")
            break()
        endif()
    endforeach()
    unset(BLA_VENDOR)
endif()
if(LAPACK_FOUND AND "${LAPACK_LIBRARIES}" MATCHES "mkl_intel_thread|ilp64")
    message(STATUS "LAPACK ${LAPACK_LIBRARIES} is Intel-threaded MKL or ILP64: OPQ codebooks will not build")
    set(LAPACK_FOUND FALSE)
endif()
if(LAPACK_FOUND)
    target_compile_definitions(fastgann PRIVATE FASTGANN_LAPACK)
    target_link_libraries(fastgann PRIVATE ${LAPACK_LIBRARIES})
else()
    message(STATUS "LAPACK not found: OPQ codebooks will not build")
endif()

# ── The graph builder: SymphonyQG (Apache-2.0), the submodule third_party/SymphonyQG at its final upstream commit, as
# the fastGANN paper's graphs were built, and the base of the per-edge codes. We patch the build-directory copies to
# expose the neighbor lists to the graph export and the per-edge PQ builder, repair the AVX2 fallback, and make FFHT's
# functions inline, so the pinned submodule stays as upstream ──
set(_symqg ${PROJECT_SOURCE_DIR}/third_party/SymphonyQG/symqglib)
if(NOT EXISTS ${_symqg}/qg/qg_builder.hpp)
    message(FATAL_ERROR "third_party/SymphonyQG is empty: run 'git submodule update --init'")
endif()
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS -march=native)
check_cxx_source_compiles("
#if !(defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__)))
#error no AVX-512 or AVX2
#endif
int main() { return 0; }" FASTGANN_SIMD)
check_cxx_source_compiles("
#if !defined(__AVX512F__)
#error no AVX-512
#endif
int main() { return 0; }" FASTGANN_AVX512)
unset(CMAKE_REQUIRED_FLAGS)
if(NOT FASTGANN_SIMD)
    message(FATAL_ERROR "fastGANN needs a CPU with AVX2 or AVX-512 for SymphonyQG's graph builder")
endif()
if(NOT FASTGANN_AVX512)
    message(WARNING "No AVX-512 on this CPU: SymphonyQG's graph builder uses its AVX2 paths, so graph builds are slower")
endif()
# The CPU search needs AVX-512 with byte/word ops (BW) and VNNI; without them it is left out and the rest builds
set(CMAKE_REQUIRED_FLAGS -march=native)
check_cxx_source_compiles("
#if !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__))
#error no AVX-512 BW and VNNI
#endif
int main() { return 0; }" FASTGANN_CPU_SEARCH)
unset(CMAKE_REQUIRED_FLAGS)
if(FASTGANN_CPU_SEARCH)
    # CpuIndex (api/cpu_index.cpp) is always built; without this definition its loads throw
    target_compile_definitions(fastgann PRIVATE FASTGANN_CPU_SEARCH)
    target_sources(fastgann PRIVATE src/index/pq_edge_index.cpp src/cpu_search/scorers/rabitq_edge.cpp
                                    src/cpu_search/scorers/pq_edge.cpp src/cpu_search/scorers/rabitq_node.cpp)
    # The per-edge scorers keep the fast-math flags of SymphonyQG's search, on compile only: no fast-math startup code
    set_source_files_properties(src/cpu_search/scorers/rabitq_edge.cpp src/cpu_search/scorers/pq_edge.cpp
        PROPERTIES COMPILE_OPTIONS -Ofast)
else()
    message(STATUS "No AVX-512 BW and VNNI on this CPU: the CPU search (CpuIndex, cpu_search) is not built")
endif()
find_program(PATCH_EXECUTABLE patch)
if(NOT PATCH_EXECUTABLE)
    message(FATAL_ERROR "fastGANN needs the 'patch' program to patch SymphonyQG's headers; install it")
endif()
set(_copy "${CMAKE_BINARY_DIR}/third_party/symqglib")
file(COPY "${_symqg}/" DESTINATION "${_copy}" PATTERN qg.hpp EXCLUDE PATTERN qg_scanner.hpp EXCLUDE
                                               PATTERN fht_avx.hpp EXCLUDE)
# FFHT's header defines its functions without inline, so only one source file could include it; the graph builder and
# the per-edge builders both do
file(READ "${_symqg}/third/ffht/fht_avx.hpp" _fht)
string(REGEX REPLACE "\n(void helper_|int fht_)" "\ninline \\1" _fht "${_fht}")
file(WRITE "${_copy}/third/ffht/fht_avx.hpp.patched" "${_fht}")
file(COPY_FILE "${_copy}/third/ffht/fht_avx.hpp.patched" "${_copy}/third/ffht/fht_avx.hpp" ONLY_IF_DIFFERENT)
file(REMOVE "${_copy}/third/ffht/fht_avx.hpp.patched")
set(_symqg_headers qg.hpp qg_scanner.hpp)
set(_symqg_patches symphonyqg-neighbors.patch symphonyqg-avx2.patch)
foreach(_header _patch IN ZIP_LISTS _symqg_headers _symqg_patches)
    set(_patched_header "${_copy}/qg/${_header}.patched")
    execute_process(COMMAND "${PATCH_EXECUTABLE}" -s -o "${_patched_header}" "${_symqg}/qg/${_header}"
                            "${PROJECT_SOURCE_DIR}/third_party/${_patch}" RESULT_VARIABLE _patched)
    if(NOT _patched EQUAL 0)
        message(FATAL_ERROR "third_party/${_patch} does not apply to third_party/SymphonyQG; run "
                            "'git submodule update' to check out the pinned commit")
    endif()
    file(COPY_FILE "${_patched_header}" "${_copy}/qg/${_header}" ONLY_IF_DIFFERENT)
    file(REMOVE "${_patched_header}")
endforeach()
target_include_directories(fastgann SYSTEM PRIVATE ${CMAKE_BINARY_DIR}/third_party)
set_source_files_properties(src/preprocessing/graph/symphonyqg_builder.cpp src/preprocessing/codebook/edge_codes.cpp
    PROPERTIES COMPILE_DEFINITIONS EIGEN_DONT_PARALLELIZE COMPILE_OPTIONS "-Ofast;-ftree-vectorize")

# ── The second graph builder: DiskANN's in-memory Vamana (MIT), the submodule third_party/DiskANN on its C++ branch. Only
# the sources that builder needs, without MKL, libaio and tcmalloc: third_party/diskann-pq.cpp and diskann-libaio.h stand
# in for what they refer to. They need one Boost header; without it or the submodule, build_graph with
# GraphBuilder::DiskANN throws ──
set(_diskann ${PROJECT_SOURCE_DIR}/third_party/DiskANN)
find_path(FASTGANN_BOOST_INCLUDE_DIR boost/dynamic_bitset.hpp DOC "Boost headers, for DiskANN's graph builder")
if(NOT EXISTS ${_diskann}/src/index.cpp)
    message(WARNING "Building without DiskANN's graph builder: third_party/DiskANN is empty; run "
                    "'git submodule update --init'")
elseif(NOT FASTGANN_BOOST_INCLUDE_DIR)
    message(WARNING "Building without DiskANN's graph builder: no Boost headers; install them (libboost-dev) or give "
                    "-DFASTGANN_BOOST_INCLUDE_DIR=<dir>")
else()
    set(_diskann_sources abstract_data_store abstract_index ann_exception distance in_mem_data_store in_mem_graph_store
                         index index_factory logger memory_mapper natural_number_map natural_number_set pq_data_store
                         pq_l2_distance scratch utils)
    list(TRANSFORM _diskann_sources PREPEND ${_diskann}/src/)
    list(TRANSFORM _diskann_sources APPEND .cpp)
    configure_file(third_party/diskann-libaio.h ${CMAKE_BINARY_DIR}/third_party/diskann/libaio.h COPYONLY)
    add_library(fastgann_diskann STATIC ${_diskann_sources} third_party/diskann-pq.cpp)
    # DiskANN's headers have names like utils.h and index.h, so only the builder's own source sees them
    set(_diskann_includes ${CMAKE_BINARY_DIR}/third_party/diskann ${_diskann}/include ${FASTGANN_BOOST_INCLUDE_DIR})
    set(_diskann_definitions USE_AVX2 ENABLE_CUSTOM_LOGGER NDEBUG)
    target_include_directories(fastgann_diskann SYSTEM PRIVATE ${_diskann_includes})
    target_compile_definitions(fastgann_diskann PRIVATE ${_diskann_definitions})
    target_compile_options(fastgann_diskann PRIVATE -Ofast -march=native -fopenmp -w)
    set_source_files_properties(src/preprocessing/graph/diskann_builder.cpp PROPERTIES
        INCLUDE_DIRECTORIES "${_diskann_includes}"
        COMPILE_DEFINITIONS "${_diskann_definitions}"
        COMPILE_OPTIONS "-Ofast;-Wno-all")
    target_sources(fastgann PRIVATE src/preprocessing/graph/diskann_builder.cpp)
    target_compile_definitions(fastgann PRIVATE FASTGANN_DISKANN)
    target_link_libraries(fastgann PRIVATE fastgann_diskann)
endif()

# ── The third graph builder: cuVS's CAGRA, the submodule third_party/cuvs. Off by default: it needs CMake 4 and downloads
# RAFT, RMM and CCCL; without it, build_graph with GraphBuilder::CAGRA throws ──
option(FASTGANN_CAGRA "Compile cuVS's CAGRA graph builder" OFF)
if(FASTGANN_CAGRA)
    set(_cagra ${CMAKE_BINARY_DIR}/third_party/cuvs-cagra)
    configure_file(third_party/cuvs-cagra.cmake ${_cagra}/CMakeLists.txt COPYONLY)
    add_subdirectory(${_cagra} ${_cagra}/build EXCLUDE_FROM_ALL)
    target_compile_definitions(fastgann PRIVATE FASTGANN_CAGRA)
    target_link_libraries(fastgann PRIVATE fastgann_cagra)
endif()

if(SKBUILD)
    if(TARGET fastgann_diskann)
        set_target_properties(fastgann_diskann PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
    set_target_properties(fastgann PROPERTIES POSITION_INDEPENDENT_CODE ON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_fastgann MODULE NO_EXTRAS python/bindings.cpp)
    target_link_libraries(_fastgann PRIVATE fastgann)
    # the installed module finds libraries it links outside the system paths where they were found. OPQ's LAPACK gets
    # its folders named: CMake leaves out folders the compiler searches by default, as module systems set up for MKL.
    set_target_properties(_fastgann PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
    if(LAPACK_FOUND)
        set(_dirs)
        foreach(_lib IN LISTS LAPACK_LIBRARIES)
            get_filename_component(_dir "${_lib}" DIRECTORY)
            if(IS_ABSOLUTE "${_lib}" AND NOT _dir MATCHES "^/(usr/)?lib")
                list(APPEND _dirs "${_dir}")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _dirs)
        set_property(TARGET _fastgann APPEND PROPERTY INSTALL_RPATH ${_dirs})
    endif()
    install(TARGETS _fastgann LIBRARY DESTINATION fastgann)
endif()

# ── The tools are part of the repository: they also see the internal headers (src/) and the tool helpers (tools/) ──
set(FASTGANN_INTERNAL_INCLUDES ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tools)

# ── Command-line tools ──
add_executable(gpu_fastgann tools/fastgann_bench.cpp)
target_link_libraries(gpu_fastgann PRIVATE fastgann)
target_include_directories(gpu_fastgann PRIVATE ${FASTGANN_INTERNAL_INCLUDES})
add_executable(build_codebook tools/build_codebook.cpp)
target_link_libraries(build_codebook PRIVATE fastgann)
add_executable(build_cache_rank tools/build_cache_rank.cpp)
target_link_libraries(build_cache_rank PRIVATE fastgann)
add_executable(build_edge_index tools/build_edge_index.cpp)
target_link_libraries(build_edge_index PRIVATE fastgann)
add_executable(build_graph tools/build_graph.cpp)
target_link_libraries(build_graph PRIVATE fastgann)
add_executable(convert_graph tools/convert_graph.cpp)
target_link_libraries(convert_graph PRIVATE fastgann)
if(FASTGANN_CPU_SEARCH)
    add_executable(cpu_search tools/cpu_search.cpp)
    target_link_libraries(cpu_search PRIVATE fastgann)
    target_include_directories(cpu_search PRIVATE ${FASTGANN_INTERNAL_INCLUDES})
endif()

if(PROJECT_IS_TOP_LEVEL)
    add_subdirectory(examples/cpp)
endif()
