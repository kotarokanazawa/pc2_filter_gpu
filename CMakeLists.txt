cmake_minimum_required(VERSION 3.0.2)
project(pc2_filter_gpu)

add_compile_options(-std=c++14)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  nodelet
  pluginlib
  sensor_msgs
  visualization_msgs
  geometry_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
)

find_program(CUDA_GCC8 gcc-8)
find_program(CUDA_GXX8 g++-8)
if(NOT CUDA_GCC8 OR NOT CUDA_GXX8)
  message(FATAL_ERROR "gcc-8 and g++-8 are required to build pc2_filter_gpu with CUDA 10.1")
endif()

set(CUDA_HOST_COMPILER ${CUDA_GXX8})
find_package(CUDA REQUIRED)

set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -O3 --use_fast_math")
message(STATUS "pc2_filter_gpu CUDA host compiler: ${CUDA_HOST_COMPILER}")
message(STATUS "pc2_filter_gpu CUDA C++ host compiler: ${CUDA_GXX8}")

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES
    pc2_filter_gpu
    self_filter_gpu_nodelet
    outlier_filter_gpu_nodelet
  CATKIN_DEPENDS
    roscpp nodelet pluginlib sensor_msgs visualization_msgs geometry_msgs tf2 tf2_ros tf2_geometry_msgs
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${CUDA_INCLUDE_DIRS}
)

# =========================
# CUDA lib (this target name is pc2_filter_gpu)
# =========================
cuda_add_library(pc2_filter_gpu
  src/gpu_self_filter.cu
  src/gpu_radius_outlier.cu
  src/gpu_distance_filter.cu
  src/gpu_cloud_merge.cu
   src/gpu_pc2_transform.cu
)

target_link_libraries(pc2_filter_gpu
  ${CUDA_LIBRARIES}
)

# =========================
# self_filter GPU nodelet
# =========================
add_library(self_filter_gpu_nodelet
  src/self_filter_gpu_nodelet.cpp
)

target_link_libraries(self_filter_gpu_nodelet
  pc2_filter_gpu
  ${catkin_LIBRARIES}
)

add_dependencies(self_filter_gpu_nodelet
  ${catkin_EXPORTED_TARGETS}
)

# =========================
# outlier_filter GPU nodelet
# =========================
add_library(outlier_filter_gpu_nodelet
  src/outlier_filter_gpu_nodelet.cpp
)

target_link_libraries(outlier_filter_gpu_nodelet
  pc2_filter_gpu
  ${catkin_LIBRARIES}
)

add_dependencies(outlier_filter_gpu_nodelet
  ${catkin_EXPORTED_TARGETS}
)



add_library(distance_filter_gpu_nodelet
  src/distance_filter_gpu_nodelet.cpp
)
target_link_libraries(distance_filter_gpu_nodelet
  pc2_filter_gpu
  ${catkin_LIBRARIES}
)
add_dependencies(distance_filter_gpu_nodelet ${catkin_EXPORTED_TARGETS})


add_library(cloud_merger_gpu_nodelet
  src/cloud_merger_gpu_nodelet.cpp
)
target_link_libraries(cloud_merger_gpu_nodelet
  pc2_filter_gpu
  ${catkin_LIBRARIES}
)
add_dependencies(cloud_merger_gpu_nodelet ${catkin_EXPORTED_TARGETS})

add_executable(merge_gpu
  src/merge_gpu.cpp
)
target_link_libraries(merge_gpu
  pc2_filter_gpu
  ${catkin_LIBRARIES}
)
add_dependencies(merge_gpu ${catkin_EXPORTED_TARGETS})


add_library(pc2_transform_gpu_nodelet
  src/pc2_transform_gpu_nodelet.cpp
)
target_link_libraries(pc2_transform_gpu_nodelet
  pc2_filter_gpu
  ${catkin_LIBRARIES}
)
add_dependencies(pc2_transform_gpu_nodelet ${catkin_EXPORTED_TARGETS})

add_executable(accumulated_cloud_gpu
  src/accumulated_cloud_gpu_node.cpp
)
target_link_libraries(accumulated_cloud_gpu
  pc2_filter_gpu
  ${catkin_LIBRARIES}
)
add_dependencies(accumulated_cloud_gpu ${catkin_EXPORTED_TARGETS})


# =========================
# Install
# =========================
install(TARGETS
  pc2_filter_gpu
  self_filter_gpu_nodelet
  outlier_filter_gpu_nodelet
  distance_filter_gpu_nodelet
  cloud_merger_gpu_nodelet
  merge_gpu
  pc2_transform_gpu_nodelet
  accumulated_cloud_gpu
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
)

install(FILES plugin.xml
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
