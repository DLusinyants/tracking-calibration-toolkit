cmake_minimum_required(VERSION 3.14)
project(trackcal_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

add_library(trackcal_core INTERFACE)
target_include_directories(trackcal_core INTERFACE include)

add_library(trackcal_native SHARED trackcal_native.cpp)
target_link_libraries(trackcal_native PRIVATE trackcal_core)
target_link_libraries(trackcal_native PRIVATE Threads::Threads)
set_target_properties(trackcal_native PROPERTIES CXX_VISIBILITY_PRESET hidden)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(trackcal_native PRIVATE -O3 -Wall -Wextra)
endif()

# Put the library next to the Python package so trackcal finds it automatically
# (single- and multi-config generators, e.g. Make/Ninja and Visual Studio).
set(PKG_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../trackcal)
set_target_properties(trackcal_native PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${PKG_DIR}
  RUNTIME_OUTPUT_DIRECTORY ${PKG_DIR})
foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
  string(TOUPPER ${cfg} CFG)
  set_target_properties(trackcal_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY_${CFG} ${PKG_DIR}
    RUNTIME_OUTPUT_DIRECTORY_${CFG} ${PKG_DIR})
endforeach()

enable_testing()
add_executable(test_core test_core.cpp)
target_link_libraries(test_core PRIVATE trackcal_core)
add_test(NAME test_core COMMAND test_core)

add_executable(pivot_calibrate pivot_cli.cpp)
target_link_libraries(pivot_calibrate PRIVATE trackcal_core)
