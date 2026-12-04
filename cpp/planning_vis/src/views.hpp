// The views' arithmetic, free of ROS. Each mirrors planning_vis_node.py's numpy step
// by step, float32 where numpy computes in float32, so the outputs are byte-identical.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

namespace planning_vis {

using Vec3 = std::array<double, 3>;

// Python's round(x, digits): correctly rounded through decimal, as CPython does it.
double round_to(double x, int digits);

// Planning's column-major int8 grid, `rows` (x) by `cols` (y), as a CV_8U mask: 1 where > 0.
cv::Mat decode_mask(const int8_t* data, int rows, int cols);

// Metres from each cell to the nearest obstacle, CV_32F: scipy's distance_transform_edt.
cv::Mat esdf_of(const cv::Mat& mask, double resolution);

// /planning/height_map's pixels: the ESDF over 2 m through JET, BGR.
cv::Mat height_map(const cv::Mat& esdf);

// /planning/occupancy_grid's data, column-major like the mask it came from.
std::vector<int8_t> occupancy_values(const cv::Mat& esdf);

// /planning/occupied_voxels_with_esdf's data: per cell (x, y, z float32, rgb uint32), x-major.
std::vector<uint8_t> esdf_cloud(const cv::Mat& esdf, const Vec3& origin, double resolution);

// /planning/occupied_voxels' data: the xyz float32 of each cell above 0.1 in planning's
// (rows, cols, layers) float32 grid, in index order. `step` is a row's bytes.
std::vector<uint8_t> voxel_cloud(const uint8_t* grid, int rows, int cols, int layers, size_t step,
                                 const Vec3& origin, double resolution);

// The collision footprint's outline in world, `samples` points per edge, from the camera
// pose (position, quaternion x y z w). `cam_offset` is in the camera's frame (robot_specs'
// cam_offset_3d); `fl`, `rl`, `hw` are the scaled front, rear and half width.
std::vector<Vec3> footprint_points(const Vec3& position, const std::array<double, 4>& quat,
                                   const Vec3& cam_offset, double fl, double rl, double hw,
                                   int samples = 21);

}  // namespace planning_vis
