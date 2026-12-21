cmake_minimum_required(VERSION 3.20)
project(joblet_cpp_reference CXX)

# Path to a clone of https://github.com/nfrechette/joblet at commit 6c8ee33ae0a0b4941da4db39301c1a30f1908852 (v1.0.0)
set(JOBLET_DIR "" CACHE PATH "Path to the C++ joblet clone")
if(NOT EXISTS "${JOBLET_DIR}/includes/joblet/joblet_tree.h")
	message(FATAL_ERROR "Set JOBLET_DIR to a clone of the C++ library")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release)
endif()

# The instruction set is pinned: the defaults of the compilers differ. Rust is built for the same one, see
# .cargo/config.toml.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
	if(MSVC)
		add_compile_options(/arch:AVX2)
	else()
		add_compile_options(-march=x86-64-v3)
	endif()
endif()

add_executable(joblet_cpp_trace trace.cpp)
target_include_directories(joblet_cpp_trace PRIVATE "${JOBLET_DIR}/includes")
target_compile_definitions(joblet_cpp_trace PRIVATE JOBLET_EVICTION_STATS JOBLET_CASCADE_STATS)

# Measured without the counters above, which cost atomics
find_package(Threads REQUIRED)
add_executable(joblet_cpp_bench bench.cpp)
target_include_directories(joblet_cpp_bench PRIVATE "${JOBLET_DIR}/includes")
target_link_libraries(joblet_cpp_bench PRIVATE Threads::Threads)
