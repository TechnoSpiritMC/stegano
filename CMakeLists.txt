cmake_minimum_required(VERSION 3.16)
project(stegano)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

message(STATUS "OpenCV include dirs: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")

add_executable(stegano main.cpp)

target_include_directories(stegano PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(stegano PRIVATE ${OpenCV_LIBS})