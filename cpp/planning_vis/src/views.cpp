#include "views.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <opencv2/imgproc.hpp>

namespace planning_vis {

double round_to(double x, int digits) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*f", digits, x);
  return std::strtod(buf, nullptr);
}

cv::Mat decode_mask(const int8_t* data, int rows, int cols) {
  cv::Mat mask(rows, cols, CV_8U);
  for (int x = 0; x < rows; ++x)
    for (int y = 0; y < cols; ++y) mask.at<uint8_t>(x, y) = data[x + static_cast<size_t>(y) * rows] > 0;
  return mask;
}

cv::Mat esdf_of(const cv::Mat& mask, double resolution) {
  const float res = static_cast<float>(resolution);
  cv::Mat dist(mask.size(), CV_32F);
  if (cv::countNonZero(mask) == 0) {
    // scipy's EDT with no obstacle measures every cell from the index (-1, 0).
    for (int x = 0; x < mask.rows; ++x)
      for (int y = 0; y < mask.cols; ++y)
        dist.at<float>(x, y) = static_cast<float>(std::sqrt((x + 1.0) * (x + 1.0) + double(y) * y));
  } else {
    cv::distanceTransform(mask == 0, dist, cv::DIST_L2, cv::DIST_MASK_PRECISE, CV_32F);
  }
  for (auto it = dist.begin<float>(); it != dist.end<float>(); ++it) *it = *it * res;
  return dist;
}

cv::Mat height_map(const cv::Mat& esdf) {
  cv::Mat v(esdf.size(), CV_8U);
  for (int x = 0; x < esdf.rows; ++x)
    for (int y = 0; y < esdf.cols; ++y) {
      float f = esdf.at<float>(x, y) / 2.0f * 255.0f;
      v.at<uint8_t>(x, y) = static_cast<uint8_t>(std::min(std::max(f, 0.0f), 255.0f));
    }
  cv::Mat img;
  cv::applyColorMap(v, img, cv::COLORMAP_JET);
  return img;
}

std::vector<int8_t> occupancy_values(const cv::Mat& esdf) {
  std::vector<int8_t> out(esdf.total());
  for (int x = 0; x < esdf.rows; ++x)
    for (int y = 0; y < esdf.cols; ++y) {
      const float e = esdf.at<float>(x, y);
      const long scaled = static_cast<long>((1.0f - e / 0.5f) * 120.0f);
      out[x + static_cast<size_t>(y) * esdf.rows] =
          static_cast<int8_t>(e <= 0.0f ? 100 : std::min(std::max(scaled, 0L), 120L));
    }
  return out;
}

std::vector<uint8_t> esdf_cloud(const cv::Mat& esdf, const Vec3& origin, double resolution) {
  cv::Mat v(esdf.size(), CV_8U);
  for (int x = 0; x < esdf.rows; ++x)
    for (int y = 0; y < esdf.cols; ++y) {
      const float clipped = std::min(std::max(esdf.at<float>(x, y), 0.0f), 1.0f);
      v.at<uint8_t>(x, y) = static_cast<uint8_t>((1.0f - clipped / 1.0f) * 255.0f);
    }
  cv::Mat colors;
  cv::applyColorMap(v, colors, cv::COLORMAP_JET);
  std::vector<uint8_t> out(esdf.total() * 16);
  uint8_t* p = out.data();
  const float z = static_cast<float>(2 * resolution + origin[2]);
  for (int x = 0; x < esdf.rows; ++x)
    for (int y = 0; y < esdf.cols; ++y, p += 16) {
      const float px = static_cast<float>(x * resolution + origin[0]);
      const float py = static_cast<float>(y * resolution + origin[1]);
      const cv::Vec3b bgr = colors.at<cv::Vec3b>(x, y);
      const uint32_t rgb = (uint32_t(bgr[2]) << 16) | (uint32_t(bgr[1]) << 8) | bgr[0];
      std::memcpy(p, &px, 4);
      std::memcpy(p + 4, &py, 4);
      std::memcpy(p + 8, &z, 4);
      std::memcpy(p + 12, &rgb, 4);
    }
  return out;
}

std::vector<uint8_t> voxel_cloud(const uint8_t* grid, int rows, int cols, int layers, size_t step,
                                 const Vec3& origin, double resolution) {
  std::vector<uint8_t> out;
  for (int i = 0; i < rows; ++i) {
    const float* row = reinterpret_cast<const float*>(grid + i * step);
    for (int j = 0; j < cols; ++j)
      for (int k = 0; k < layers; ++k) {
        if (!(row[static_cast<size_t>(j) * layers + k] > 0.1f)) continue;
        const float xyz[3] = {static_cast<float>(origin[0] + i * resolution),
                              static_cast<float>(origin[1] + j * resolution),
                              static_cast<float>(origin[2] + k * resolution)};
        const auto* b = reinterpret_cast<const uint8_t*>(xyz);
        out.insert(out.end(), b, b + sizeof(xyz));
      }
  }
  return out;
}

std::vector<Vec3> footprint_points(const Vec3& position, const std::array<double, 4>& quat,
                                   const Vec3& cam_offset, double fl, double rl, double hw,
                                   int samples) {
  // scipy's Rotation.from_quat(...).as_matrix(): normalise, then the quaternion's matrix.
  const double n = std::sqrt(quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3]);
  const double x = quat[0] / n, y = quat[1] / n, z = quat[2] / n, w = quat[3] / n;
  const double x2 = x * x, y2 = y * y, z2 = z * z, w2 = w * w;
  const double xy = x * y, zw = z * w, xz = x * z, yw = y * w, yz = y * z, xw = x * w;
  const double R[3][3] = {{x2 - y2 - z2 + w2, 2 * (xy - zw), 2 * (xz + yw)},
                          {2 * (xy + zw), -x2 + y2 - z2 + w2, 2 * (yz - xw)},
                          {2 * (xz - yw), 2 * (yz + xw), -x2 - y2 + z2 + w2}};
  Vec3 center, forward, left;
  for (int i = 0; i < 3; ++i) {
    center[i] = position[i] - (R[i][0] * cam_offset[0] + R[i][1] * cam_offset[1] + R[i][2] * cam_offset[2]);
    forward[i] = R[i][2];
    left[i] = R[i][0];
  }
  std::array<Vec3, 4> corners;
  for (int i = 0; i < 3; ++i) {
    corners[0][i] = center[i] + forward[i] * fl + left[i] * hw;
    corners[1][i] = center[i] + forward[i] * fl - left[i] * hw;
    corners[2][i] = center[i] - forward[i] * rl - left[i] * hw;
    corners[3][i] = center[i] - forward[i] * rl + left[i] * hw;
  }
  std::vector<Vec3> out;
  out.reserve(4 * samples);
  for (int c = 0; c < 4; ++c)
    for (int s = 0; s < samples; ++s) {
      const double t = double(s) / (samples - 1);
      Vec3 p;
      for (int i = 0; i < 3; ++i) p[i] = (1.0 - t) * corners[c][i] + t * corners[(c + 1) % 4][i];
      out.push_back(p);
    }
  return out;
}

}  // namespace planning_vis
