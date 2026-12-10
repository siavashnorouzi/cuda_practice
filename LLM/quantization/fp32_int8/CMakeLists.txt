cmake_minimum_required(VERSION 3.18)

project(quantization LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(quantization main.cpp)
target_compile_options(quantization PRIVATE -Wall -Wextra)
