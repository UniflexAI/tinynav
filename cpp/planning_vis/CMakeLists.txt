cmake_minimum_required(VERSION 3.8)
project(planning_vis CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
# No FMA contraction: the arithmetic must round op by op, as numpy's does.
add_compile_options(-Wall -Wextra -ffp-contract=off)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)

add_executable(planning_vis src/main.cpp src/views.cpp)
target_include_directories(planning_vis PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(planning_vis ${OpenCV_LIBS})
ament_target_dependencies(planning_vis rclcpp nav_msgs sensor_msgs geometry_msgs std_msgs)

install(TARGETS planning_vis DESTINATION lib/${PROJECT_NAME})
ament_package()
