// control.hpp over stdin, one event per line, for test/parity.py:
//   L <max_linear_acc> <max_linear_vel> <max_angular_vel> <min_linear_vel>
//     <min_angular_vel> <min_spin_vel> <yaw_bias> <now>    construct
//   O qx qy qz qw          odometry        S 0|1   /nav/paused
//   A 0|1                  /nav/active     T now   timer tick
//   P now n (x y z qx qy qz qw)*n          path
// Each event prints one line: what was published ("-" for nothing), whether the
// bias is due to be said, then the state.
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "cmd_vel_control/control.hpp"

using namespace cmd_vel_control;

int main() {
  std::unique_ptr<Control> c;
  std::string ev;
  while (std::cin >> ev) {
    bool pub = false, due = false;
    Cmd cmd;
    if (ev == "L") {
      Limits l;
      double bias, now;
      std::cin >> l.max_linear_acc >> l.max_linear_vel >> l.max_angular_vel >> l.min_linear_vel >>
          l.min_angular_vel >> l.min_spin_vel >> bias >> now;
      c = std::make_unique<Control>(l, bias, now);
    } else if (ev == "O") {
      Quat q;
      std::cin >> q.x >> q.y >> q.z >> q.w;
      c->set_pose(q);
    } else if (ev == "S") {
      int v;
      std::cin >> v;
      c->set_paused(v);
    } else if (ev == "A") {
      int v;
      std::cin >> v;
      pub = c->set_nav_active(v);
    } else if (ev == "T") {
      double now;
      std::cin >> now;
      const auto t = c->tick(now);
      pub = t.publish, cmd = t.cmd, due = t.bias_due;
    } else if (ev == "P") {
      double now;
      size_t n;
      std::cin >> now >> n;
      std::vector<Pose> poses(n);
      for (auto& p : poses) std::cin >> p.x >> p.y >> p.z >> p.q.x >> p.q.y >> p.q.z >> p.q.w;
      c->path(poses.data(), n, now);
    } else {
      std::fprintf(stderr, "unknown event %s\n", ev.c_str());
      return 1;
    }
    if (pub) std::printf("%.17g %.17g %.17g", cmd.vx, cmd.vy, cmd.wz);
    else std::printf("- - -");
    std::printf(" %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g", due, c->latest().vx, c->latest().wz,
                c->prev().vx, c->prev().wz, c->yaw_bias(), c->path_period_ema(), c->bias_settle());
    if (c->has_bias_heading()) std::printf(" %.17g", c->bias_heading());
    else std::printf(" -");
    if (c->has_path_update()) std::printf(" %.17g\n", c->last_path_update_time());
    else std::printf(" -\n");
  }
}
