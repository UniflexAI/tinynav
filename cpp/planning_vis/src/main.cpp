// planning_vis: planning_node's operator views, rebuilt from /planning/obstacle_mask and
// /planning/occupancy_3d, each only while it has a subscriber. The robot's numbers come
// on the command line from tinynav/core/planning_vis_cpp.py, which reads robot_specs.
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <geometry_msgs/msg/point32.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <std_msgs/msg/float32.hpp>

#include "views.hpp"

using nav_msgs::msg::OccupancyGrid;
using nav_msgs::msg::Odometry;
using sensor_msgs::msg::Image;
using sensor_msgs::msg::PointCloud;
using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;
using namespace std::chrono_literals;

namespace {

struct Config {
  std::array<double, 3> footprint;  // front_len, rear_len, half_width: the body
  planning_vis::Vec3 cam_offset;
  std::array<double, 3> scale;  // the rig's footprint_scale, per direction
  std::array<double, 2> scale_range;
  std::vector<std::string> scale_topics;  // footprint_scale in use, one per direction
};

Config parse(const std::vector<std::string>& args) {
  std::map<std::string, std::vector<std::string>> opts;
  std::string key;
  for (size_t i = 1; i < args.size(); ++i) {
    if (args[i].rfind("--", 0) == 0) key = args[i].substr(2), opts[key];
    else if (!key.empty()) opts[key].push_back(args[i]);
  }
  auto nums = [&](const std::string& k, size_t n) {
    const auto& v = opts[k];
    if (v.size() != n) {
      std::cerr << "planning_vis: --" << k << " takes " << n << " values\n";
      std::exit(2);
    }
    std::vector<double> out;
    for (const auto& s : v) out.push_back(std::stod(s));
    return out;
  };
  Config c;
  auto f = nums("footprint", 3), o = nums("cam-offset", 3), s = nums("scale", 3), r = nums("scale-range", 2);
  std::copy(f.begin(), f.end(), c.footprint.begin());
  std::copy(o.begin(), o.end(), c.cam_offset.begin());
  std::copy(s.begin(), s.end(), c.scale.begin());
  std::copy(r.begin(), r.end(), c.scale_range.begin());
  c.scale_topics = opts["scale-topics"];
  if (c.scale_topics.size() != 3) {
    std::cerr << "planning_vis: --scale-topics takes 3 topics\n";
    std::exit(2);
  }
  return c;
}

std::vector<PointField> fields(const std::vector<std::pair<std::string, uint8_t>>& named) {
  std::vector<PointField> out;
  uint32_t offset = 0;
  for (const auto& [name, type] : named) {
    PointField f;
    f.name = name, f.offset = offset, f.datatype = type, f.count = 1;
    out.push_back(f);
    offset += 4;
  }
  return out;
}

PointCloud2 cloud(const std_msgs::msg::Header& header, const std::vector<PointField>& fields,
                  std::vector<uint8_t>&& data) {
  PointCloud2 msg;
  msg.header = header;
  msg.height = 1;
  msg.point_step = 4 * fields.size();
  msg.width = data.size() / msg.point_step;
  msg.row_step = msg.point_step * msg.width;
  msg.fields = fields;
  msg.is_bigendian = false;
  msg.is_dense = false;
  msg.data = std::move(data);
  return msg;
}

class PlanningVis : public rclcpp::Node {
 public:
  explicit PlanningVis(Config cfg)
      : Node("planning_vis_node", rclcpp::NodeOptions().start_parameter_services(false)),
        cfg_(std::move(cfg)),
        scale_(cfg_.scale),
        xyz_fields_(fields({{"x", PointField::FLOAT32}, {"y", PointField::FLOAT32}, {"z", PointField::FLOAT32}})),
        esdf_fields_(fields({{"x", PointField::FLOAT32}, {"y", PointField::FLOAT32},
                             {"z", PointField::FLOAT32}, {"rgb", PointField::UINT32}})) {
    height_map_pub_ = create_publisher<Image>("/planning/height_map", 10);
    occupancy_grid_pub_ = create_publisher<OccupancyGrid>("/planning/occupancy_grid", 10);
    voxels_pub_ = create_publisher<PointCloud2>("/planning/occupied_voxels", 10);
    voxels_esdf_pub_ = create_publisher<PointCloud2>("/planning/occupied_voxels_with_esdf", 10);
    footprint_pub_ = create_publisher<PointCloud>("/planning/footprint", 10);
    mask_sub_ = create_subscription<OccupancyGrid>(
        "/planning/obstacle_mask", 10, [this](OccupancyGrid::ConstSharedPtr m) { on_mask(*m); });
    odom_sub_ = create_subscription<Odometry>(
        "/slam/odometry_visual", 10, [this](Odometry::ConstSharedPtr m) { on_odom(*m); });
    for (size_t d = 0; d < cfg_.scale_topics.size(); ++d)
      scale_subs_.push_back(create_subscription<std_msgs::msg::Float32>(
          cfg_.scale_topics[d], 10, [this, d](std_msgs::msg::Float32::ConstSharedPtr m) { on_scale(d, m->data); }));
    // planning sends the grid only while it has a reader: read it only while a cloud is watched
    timer_ = create_wall_timer(1s, [this] { sync_grid_subscription(); });
  }

 private:
  struct Mask {
    std_msgs::msg::Header header;
    double resolution;
    planning_vis::Vec3 origin;
    cv::Mat esdf;
  };

  void sync_grid_subscription() {
    const bool wanted = voxels_pub_->get_subscription_count() > 0 || voxels_esdf_pub_->get_subscription_count() > 0;
    if (wanted && !grid_sub_)
      grid_sub_ = create_subscription<Image>("/planning/occupancy_3d", 1,
                                             [this](Image::ConstSharedPtr m) { grid_ = m, publish_clouds(); });
    else if (!wanted && grid_sub_)
      grid_sub_.reset();
  }

  void on_mask(const OccupancyGrid& msg) {
    const bool wants_map = height_map_pub_->get_subscription_count() > 0;
    const bool wants_grid = occupancy_grid_pub_->get_subscription_count() > 0;
    if (!(wants_map || wants_grid || grid_sub_)) return;
    const double resolution = planning_vis::round_to(msg.info.resolution, 6);
    const auto& p = msg.info.origin.position;
    cv::Mat mask = planning_vis::decode_mask(msg.data.data(), msg.info.height, msg.info.width);
    mask_ = Mask{msg.header, resolution, {p.x, p.y, p.z}, planning_vis::esdf_of(mask, resolution)};
    if (wants_map) {
      const cv::Mat img = planning_vis::height_map(mask_->esdf);
      Image out;
      out.header = msg.header;
      out.height = img.rows;
      out.width = img.cols;
      out.encoding = "bgr8";
      out.is_bigendian = false;
      out.step = img.cols * 3;
      out.data.assign(img.data, img.data + img.total() * 3);
      height_map_pub_->publish(out);
    }
    if (wants_grid) {
      OccupancyGrid out;
      out.header = msg.header;
      out.info = msg.info;
      out.data = planning_vis::occupancy_values(mask_->esdf);
      occupancy_grid_pub_->publish(out);
    }
    publish_clouds();
  }

  // Once the mask and the grid of the same planning step have both arrived.
  void publish_clouds() {
    if (!mask_ || !grid_ || grid_->header.stamp != mask_->header.stamp) return;
    const Image::ConstSharedPtr grid = std::move(grid_);
    const int layers = sensor_msgs::image_encodings::numChannels(grid->encoding);
    // planning puts the mask plane at mid-height of its grid
    planning_vis::Vec3 origin = mask_->origin;
    origin[2] -= layers * mask_->resolution / 2;
    if (voxels_pub_->get_subscription_count() > 0)
      voxels_pub_->publish(cloud(mask_->header, xyz_fields_,
                                 planning_vis::voxel_cloud(grid->data.data(), grid->height, grid->width,
                                                           layers, grid->step, origin, mask_->resolution)));
    if (voxels_esdf_pub_->get_subscription_count() > 0)
      voxels_esdf_pub_->publish(
          cloud(mask_->header, esdf_fields_, planning_vis::esdf_cloud(mask_->esdf, origin, mask_->resolution)));
  }

  // One direction's factor in use; the others stay as last said. A value that is not a
  // factor is not drawn.
  void on_scale(size_t direction, float data) {
    const double value = data;
    if (!std::isfinite(value) || value < cfg_.scale_range[0] || value > cfg_.scale_range[1]) return;
    scale_[direction] = planning_vis::round_to(value, 4);
  }

  void on_odom(const Odometry& msg) {
    if (footprint_pub_->get_subscription_count() == 0) return;
    const auto& p = msg.pose.pose.position;
    const auto& q = msg.pose.pose.orientation;
    const auto& f = cfg_.footprint;
    PointCloud out;
    out.header.stamp = msg.header.stamp;
    out.header.frame_id = "world";
    for (const auto& pt : planning_vis::footprint_points({p.x, p.y, p.z}, {q.x, q.y, q.z, q.w}, cfg_.cam_offset,
                                                         f[0] * scale_[0], f[1] * scale_[1], f[2] * scale_[2])) {
      geometry_msgs::msg::Point32 p32;
      p32.x = pt[0], p32.y = pt[1], p32.z = pt[2];
      out.points.push_back(p32);
    }
    footprint_pub_->publish(out);
  }

  const Config cfg_;
  std::array<double, 3> scale_;
  const std::vector<PointField> xyz_fields_, esdf_fields_;
  std::optional<Mask> mask_;
  Image::ConstSharedPtr grid_;
  rclcpp::Publisher<Image>::SharedPtr height_map_pub_;
  rclcpp::Publisher<OccupancyGrid>::SharedPtr occupancy_grid_pub_;
  rclcpp::Publisher<PointCloud2>::SharedPtr voxels_pub_, voxels_esdf_pub_;
  rclcpp::Publisher<PointCloud>::SharedPtr footprint_pub_;
  rclcpp::Subscription<OccupancyGrid>::SharedPtr mask_sub_;
  rclcpp::Subscription<Odometry>::SharedPtr odom_sub_;
  std::vector<rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr> scale_subs_;
  rclcpp::Subscription<Image>::SharedPtr grid_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<PlanningVis>(parse(rclcpp::remove_ros_arguments(argc, argv)));
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
