cmake_minimum_required(VERSION 3.16)
project(neural_cppi_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(neural_cppi_core INTERFACE)
target_include_directories(neural_cppi_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_options(neural_cppi_core INTERFACE /W4 /O2)
else()
    target_compile_options(neural_cppi_core INTERFACE -Wall -Wextra -Wpedantic)
endif()

add_executable(neural_cppi_runner src/main.cpp)
target_link_libraries(neural_cppi_runner PRIVATE neural_cppi_core)

enable_testing()
add_executable(neural_cppi_cpp_tests tests/test_runner.cpp)
target_link_libraries(neural_cppi_cpp_tests PRIVATE neural_cppi_core Threads::Threads)
add_test(NAME neural_cppi_cpp_tests COMMAND neural_cppi_cpp_tests)
