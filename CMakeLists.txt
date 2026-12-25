cmake_minimum_required(VERSION 3.20)
project(robot_vision_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(RVE_PROCESSOR "native" CACHE STRING "What to build for, as in -march")

find_package(Threads REQUIRED)
add_library(rve SHARED src/api.cpp src/detect.cpp src/engine.cpp src/onnx.cpp src/quantize.cpp)
# Results have to be the same on every processor, so multiply and add may not be merged.
target_compile_options(rve PRIVATE -O3 -march=${RVE_PROCESSOR} -ffp-contract=off -Wall -Wextra -Wno-psabi)
target_link_libraries(rve PRIVATE Threads::Threads)
