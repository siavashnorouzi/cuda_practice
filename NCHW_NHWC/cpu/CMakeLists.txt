cmake_minimum_required(VERSION 3.18)

project(nchw_nhwc_cpu LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(nchw_nhwc main.cpp)
target_compile_options(nchw_nhwc PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3 -march=native>)

enable_testing()
add_test(NAME small  COMMAND nchw_nhwc 2 3 4 5)
add_test(NAME odd    COMMAND nchw_nhwc 1 7 13 17)
add_test(NAME resnet COMMAND nchw_nhwc 8 64 56 56)
