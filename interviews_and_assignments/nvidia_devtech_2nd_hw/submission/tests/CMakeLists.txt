cmake_minimum_required(VERSION 3.16)
project(candy_unit_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)

add_executable(table_driven
    table_driven.cpp
)

add_executable(property_based
    property_based.cpp
)

target_include_directories(table_driven 
    PUBLIC ${CMAKE_SOURCE_DIR}/include)

target_include_directories(property_based 
    PUBLIC ${CMAKE_SOURCE_DIR}/include)

target_link_libraries(table_driven PUBLIC core)
target_link_libraries(property_based PUBLIC core)