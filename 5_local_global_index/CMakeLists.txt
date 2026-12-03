#
# Copyright 2025 Tapish Narwal
# SPDX-License-Identifier: ISC
#

cmake_minimum_required(VERSION 3.25)

project(local_global_index LANGUAGES CXX VERSION 1.0)

# force enable CUDA backend
set(alpaka_DEP_CUDA ON)

include(FetchContent)
FetchContent_Declare(alpaka GIT_REPOSITORY https://github.com/alpaka-group/alpaka.git GIT_TAG 3.0.0)
FetchContent_MakeAvailable(alpaka)

# name of the executable
set(_TARGET_NAME alpaka_task)
# Create the executable target from the source file
add_executable(${_TARGET_NAME} main.cpp)

# include helper code for the task
target_include_directories(${_TARGET_NAME} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../helper)
# task specific helpers
target_include_directories(${_TARGET_NAME} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/include)

# Link the alpaka library to the executable
target_link_libraries(${_TARGET_NAME} PRIVATE alpaka::alpaka)

# Disable deprecation warning on Nvidia Tesla P100
target_compile_options(${_TARGET_NAME} PRIVATE  "-Wno-deprecated-gpu-targets")

# Finalize the alpaka configuration for this target
# This sets up backend-specific compiler flags and dependencies
alpaka_finalize(${_TARGET_NAME})


option(enable_graph_png "Render data in graph.png. Requires gnuplot." OFF)

if(enable_graph_png)
    FetchContent_Declare(matplotplusplus
            GIT_REPOSITORY https://github.com/alandefreitas/matplotplusplus
            GIT_TAG origin/master)
    FetchContent_GetProperties(matplotplusplus)
    if(NOT matplotplusplus_POPULATED)
        FetchContent_Populate(matplotplusplus)
        add_subdirectory(${matplotplusplus_SOURCE_DIR} ${matplotplusplus_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()

    target_link_libraries(${_TARGET_NAME} PRIVATE matplot)
    target_compile_options(${_TARGET_NAME} PRIVATE  "-DDRAW_GRAPH_PNG")
endif()
