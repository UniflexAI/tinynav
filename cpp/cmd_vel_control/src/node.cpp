// tinynav/platforms/cmd_vel_control.py in rclcpp, around control.hpp. Started by
// tinynav/platforms/cmd_vel_control_cpp.py, which passes robot_specs' values, so
// robot_specs stays the one source of them.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cmd_vel_control/control.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"

namespace {

using cmd_vel_control::Control;

double monotonic() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The bias saved at `path`, 0 when there is none or it cannot be read.
double read_yaw_bias(const std::string& path, const rclcpp::Logger& log) {
  std::ifstream f(path);
  if (!f) return 0.0;
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();
  const auto key = text.find("\"rad_per_m\"");
  const auto colon = key == std::string::npos ? key : text.find(':', key);
  if (colon != std::string::npos) {
    const char* start = text.c_str() + colon + 1;
    char* end = nullptr;
    const double v = std::strtod(start, &end);
    if (end != start) return v;
  }
  RCLCPP_WARN(log, "ignoring %s, not a yaw bias (%s)", path.c_str(), text.c_str());
  return 0.0;
}

void write_yaw_bias(const std::string& path, double rad_per_m) {
  std::filesystem::create_directories(std::filesystem::path(path).parent_path());
  {
    std::ofstream f(path + ".tmp");
    char buf[64];
    std::snprintf(buf, sizeof buf, "{\"rad_per_m\": %.17g}", rad_per_m);
    f << buf;
  }
  std::filesystem::rename(path + ".tmp", path);
}

class CmdVelControlNode : public rclcpp::Node {
 public:
  CmdVelControlNode(const cmd_vel_control::Limits& limits, std::string yaw_bias_path)
      : Node("cmd_vel_control_node", rclcpp::NodeOptions().start_parameter_services(false)),
        yaw_bias_path_(std::move(yaw_bias_path)),
        control_(limits, read_yaw_bias(yaw_bias_path_, get_logger()), monotonic()) {
    pub_ = create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "/slam/odometry", 10, [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {
          const auto& o = m->pose.pose.orientation;
          control_.set_pose({o.x, o.y, o.z, o.w});
        });
    path_sub_ = create_subscription<nav_msgs::msg::Path>(
        "/planning/trajectory_path", 10, [this](nav_msgs::msg::Path::ConstSharedPtr m) { on_path(*m); });
    const auto latched = rclcpp::QoS(1).transient_local();
    paused_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/nav/paused", latched, [this](std_msgs::msg::Bool::ConstSharedPtr m) { control_.set_paused(m->data); });
    active_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/nav/active", latched, [this](std_msgs::msg::Bool::ConstSharedPtr m) {
          if (control_.set_nav_active(m->data)) pub_->publish(geometry_msgs::msg::Twist());
        });
    // On the node's clock, as rclpy's create_timer is.
    timer_ = rclcpp::create_timer(this, get_clock(), rclcpp::Duration::from_seconds(1.0 / Control::cmd_rate_hz),
                                  [this] { on_tick(); });
  }

  ~CmdVelControlNode() override { RCLCPP_INFO(get_logger(), "Destroying cmd_vel_control connection."); }

 private:
  void on_path(const nav_msgs::msg::Path& m) {
    poses_.resize(m.poses.size());
    for (size_t i = 0; i < m.poses.size(); ++i) {
      const auto& p = m.poses[i].pose;
      poses_[i] = {p.position.x, p.position.y, p.position.z,
                   {p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w}};
    }
    if (!control_.path(poses_.data(), poses_.size(), monotonic())) return;
    const auto& c = control_.latest();
    RCLCPP_DEBUG(get_logger(), "cmd vx=%.3f vyaw=%.3f path_age=%.2fs path_dt_ema=%.2fs lookahead=%zu",
                 c.vx, c.wz, monotonic() - control_.last_path_update_time(), control_.path_period_ema(),
                 std::min(Control::lookahead_steps, poses_.size() - 1));
  }

  void on_tick() {
    const auto t = control_.tick(monotonic());
    if (t.bias_due) {
      RCLCPP_INFO(get_logger(), "yaw bias %+.2f deg/m", control_.yaw_bias() * 180.0 / M_PI);
      write_yaw_bias(yaw_bias_path_, control_.yaw_bias());
    }
    if (!t.publish) return;
    geometry_msgs::msg::Twist out;
    out.linear.x = t.cmd.vx;
    out.linear.y = t.cmd.vy;
    out.angular.z = t.cmd.wz;
    pub_->publish(out);
  }

  std::string yaw_bias_path_;
  Control control_;
  std::vector<cmd_vel_control::Pose> poses_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr path_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr paused_sub_, active_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

// `--name value` pairs, every one of `names` required.
std::map<std::string, std::string> parse(const std::vector<std::string>& args,
                                         const std::vector<std::string>& names) {
  std::map<std::string, std::string> out;
  for (size_t i = 1; i + 1 < args.size(); i += 2) {
    if (args[i].rfind("--", 0) != 0) throw std::invalid_argument("expected --name, got " + args[i]);
    out[args[i].substr(2)] = args[i + 1];
  }
  if (args.size() % 2 == 0) throw std::invalid_argument("--" + args.back().substr(2) + " has no value");
  for (const auto& n : names)
    if (!out.count(n)) throw std::invalid_argument("missing --" + n);
  if (out.size() != names.size()) throw std::invalid_argument("unknown argument");
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  std::map<std::string, std::string> a;
  try {
    a = parse(rclcpp::remove_ros_arguments(argc, argv),
              {"max_linear_acc", "max_linear_vel", "max_angular_vel", "min_linear_vel",
               "min_angular_vel", "min_spin_vel", "yaw_bias_path"});
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "cmd_vel_control: %s\n", e.what());
    return 2;
  }
  auto num = [&](const char* k) { return std::stod(a[k]); };
  const cmd_vel_control::Limits limits{num("max_linear_acc"), num("max_linear_vel"),
                                       num("max_angular_vel"), num("min_linear_vel"),
                                       num("min_angular_vel"), num("min_spin_vel")};
  {
    auto node = std::make_shared<CmdVelControlNode>(limits, a["yaw_bias_path"]);
    rclcpp::spin(node);
  }
  rclcpp::shutdown();
  return 0;
}
