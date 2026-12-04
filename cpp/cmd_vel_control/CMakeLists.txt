cmake_minimum_required(VERSION 3.8)
project(cmd_vel_control)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(cmd_vel_control src/node.cpp)
target_include_directories(cmd_vel_control PRIVATE include)
ament_target_dependencies(cmd_vel_control rclcpp geometry_msgs nav_msgs std_msgs)
install(TARGETS cmd_vel_control DESTINATION lib/${PROJECT_NAME})

# The control law alone, driven over stdin by test/parity.py; not installed.
add_executable(cmd_vel_control_replay test/replay.cpp)
target_include_directories(cmd_vel_control_replay PRIVATE include)

ament_package()
