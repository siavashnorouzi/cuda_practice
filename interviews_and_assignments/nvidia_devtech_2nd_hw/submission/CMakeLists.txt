cmake_minimum_required(VERSION 3.16)
project(trick_or_treat LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)

option(ENABLE_TESTS "Build test executables" OFF)

add_library(core src/solver.cpp src/input_parser.cpp)
target_include_directories(core PUBLIC include)

add_executable(${PROJECT_NAME}
    main.cpp)

target_include_directories(${PROJECT_NAME} PUBLIC include)
target_link_libraries(${PROJECT_NAME} PRIVATE core)

if (ENABLE_TESTS)
    add_subdirectory(tests)
endif()