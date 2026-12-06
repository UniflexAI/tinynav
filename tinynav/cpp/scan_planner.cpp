// The local trajectory of SCAN-Planner, in the plane: a uniform cubic B-spline from the robot's
// state to a local target whose first and last three control points are fixed, the rest
// optimized by L-BFGS against jerk, speed and acceleration, and EGO-Planner's
// rebound collision term -- control points pushed out of an obstacle along an A* way around
// it -- then refit to longer times when it breaks the limits. A position-only trajectory:
// the heading is the tangent, and turning in place belongs to whoever drives it.
//
// The dead-end recovery (reach) is from the paper, Sec. V-C, which the released code does
// not hold. The body term (Optimizer::body_cost) is not SCAN's; the movers' term
// (Optimizer::dyn_cost) is FAPP's.
//
// Adapted from SCAN-Planner (Zheng, Chen, Fu, Yang, Qin; https://github.com/wuyi2121/SCAN-Planner,
// commit 348e8a5, Apache License 2.0; it builds on EGO-Planner): bspline_opt/src/
// bspline_optimizer.cpp (initControlPoints, check_collision_and_rebound, the smoothness,
// rebound distance, feasibility and fitness costs, rebound_optimize, refine_optimize),
// bspline_opt/src/uniform_bspline.cpp (parameterizeToBspline, checkFeasibility) and
// plan_manage/src/planner_manager.cpp (reboundReplan's init, optimize and refine steps,
// refineTrajAlgo, reparamBspline, checkDynamicFeasibility). Changes: two dimensions; the
// occupancy test is the body's circles against a signed distance grid instead of a double
// cylinder in an inflated voxel map, on the A* too (dyn_a_star.cpp); the B-spline is
// evaluated by its uniform cubic basis; the feasibility cost and check limit the norms of
// velocity and acceleration, as the paper's Eq. 13, not each axis; a yaw where neighbouring
// control points coincide (a trajectory coming to rest) is the last one that was defined,
// not 0; refinement stretches time uniformly; the random
// initial guess is two quintics through the random point instead of a minimum-snap
// polynomial; no ROS, results are returned instead of logged.
//
// The escape's smoothing (escape_smooth) builds and optimises its quintic with SplineTrajectory
// (https://github.com/Bziyue/SplineTrajectory, commit 2c9456dc59153e822a63951cf5ca1c103fe1c272,
// MIT License): third_party/SplineTrajectory/ holds its SplineTrajectory.hpp, SplineOptimizer.hpp
// and LICENSE unchanged. Its solver is third_party/lbfgs.hpp (LBFGS-Lite, MIT), as SCAN's is.
//
// Frames: world x, y; grids are indexed [x cell, y cell], C order, cell i covering
// [origin + i * res, origin + (i + 1) * res).
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <random>
#include <string>
#include <vector>

#include "third_party/SplineTrajectory/SplineOptimizer.hpp"
#include "third_party/lbfgs.hpp"

namespace py = pybind11;
using SdfArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

namespace {

constexpr int ORDER = 3;

struct Grid {
  const float *d;
  int nx, ny;
  double res, ox, oy;

  bool inside(const Eigen::Vector2d &p) const {
    return p(0) > ox && p(1) > oy && p(0) < ox + nx * res && p(1) < oy + ny * res;
  }
  double cell(int i, int j) const {
    i = std::clamp(i, 0, nx - 1);
    j = std::clamp(j, 0, ny - 1);
    return static_cast<double>(d[static_cast<size_t>(i) * ny + j]);
  }
  // Distance (m) at a world point, bilinear over the cell centres, and its gradient.
  double at(const Eigen::Vector2d &p, Eigen::Vector2d *grad = nullptr) const {
    const double fx = (p(0) - ox) / res - 0.5, fy = (p(1) - oy) / res - 0.5;
    const int i0 = static_cast<int>(std::floor(fx)), j0 = static_cast<int>(std::floor(fy));
    const double ax = fx - i0, ay = fy - j0;
    const double v00 = cell(i0, j0), v10 = cell(i0 + 1, j0), v01 = cell(i0, j0 + 1), v11 = cell(i0 + 1, j0 + 1);
    if (grad) {
      (*grad)(0) = ((1 - ay) * (v10 - v00) + ay * (v11 - v01)) / res;
      (*grad)(1) = ((1 - ax) * (v01 - v00) + ax * (v11 - v10)) / res;
    }
    return (1 - ax) * (1 - ay) * v00 + ax * (1 - ay) * v10 + (1 - ax) * ay * v01 + ax * ay * v11;
  }
};

// The body as equal circles: centres at offsets `off` (m; rows forward, left) from the control
// centre in the body frame, each needing `r` + `margin` (m) of distance. Off the grid counts as
// occupied.
struct Body {
  Eigen::MatrixX2d off;
  double r, margin;

  int size() const { return static_cast<int>(off.rows()); }
  // The farthest centre from the control centre (m).
  double reach() const { return off.rowwise().norm().maxCoeff(); }
};

Body make_body(const Eigen::MatrixXd &circ, double r, double margin) {
  if (circ.cols() != 2 || circ.rows() == 0) throw std::runtime_error("circ must be (n, 2) offsets, n >= 1");
  return Body{circ, r, margin};
}

// Circle k's centre for the body at `p` facing `u` = (cos yaw, sin yaw).
Eigen::Vector2d centre(const Body &b, int k, const Eigen::Vector2d &p, const Eigen::Vector2d &u) {
  return p + b.off(k, 0) * u + b.off(k, 1) * Eigen::Vector2d(-u(1), u(0));
}

// The one per-circle test, on a distance grid `g`: the circle at `c` keeps `need` (m), or --
// given `c0`, where it was a pose before -- gets no nearer than there. Off the grid it fails.
bool keeps(const Grid &g, const Eigen::Vector2d &c, double need, const Eigen::Vector2d *c0 = nullptr) {
  if (!g.inside(c)) return false;
  const double d = g.at(c);
  // A body sliding along what it is pressed to reads the same distance to rounding.
  return d >= need || (c0 && g.inside(*c0) && d >= g.at(*c0) - 1e-9);
}

// The seen rule on `u`, the distance to the nearest unseen cell: the circle at `c` on a seen
// cell, and its radius `r` off unseen ones or no nearer them than at `c0`.
bool seen_circle(const Grid &u, const Eigen::Vector2d &c, const Eigen::Vector2d &c0, double r) {
  return u.inside(c) && u.at(c) > 0.0 && keeps(u, c, r, &c0);
}

// `outside_free`: off the grid counts as free instead -- the virtual layer of a hypothesis way.
bool occupied(const Grid &g, const Body &b, const Eigen::Vector2d &p, double yaw, bool outside_free = false) {
  const Eigen::Vector2d u(std::cos(yaw), std::sin(yaw));
  for (int k = 0; k < b.size(); k++) {
    const Eigen::Vector2d c = centre(b, k, p, u);
    if (outside_free && !g.inside(c)) continue;
    if (!keeps(g, c, b.r + b.margin)) return true;
  }
  return false;
}

double segment_yaw(const Eigen::Vector2d &from, const Eigen::Vector2d &to) {
  const Eigen::Vector2d d = to - from;
  return d.squaredNorm() < 1e-8 ? 0.0 : std::atan2(d(1), d(0));
}

// --- uniform cubic B-spline, control points as columns, knot interval ts ---
struct Bspline {
  Eigen::MatrixXd P;   // (2, N)
  double ts;

  double duration() const { return (P.cols() - ORDER) * ts; }
  // The `d`-th derivative (0..2) at time t, clamped to [0, duration].
  Eigen::Vector2d eval(double t, int d = 0) const {
    const int nseg = static_cast<int>(P.cols()) - ORDER;
    const double u = std::clamp(t / ts, 0.0, static_cast<double>(nseg));
    const int k = std::min(static_cast<int>(std::floor(u)), nseg - 1);
    const double s = u - k;
    Eigen::Vector4d w;
    if (d == 0)
      w << std::pow(1 - s, 3) / 6, (3 * s * s * s - 6 * s * s + 4) / 6, (-3 * s * s * s + 3 * s * s + 3 * s + 1) / 6,
          s * s * s / 6;
    else if (d == 1)
      w << -(1 - s) * (1 - s) / 2 / ts, (3 * s * s - 4 * s) / 2 / ts, (-3 * s * s + 2 * s + 1) / 2 / ts,
          s * s / 2 / ts;
    else
      w << (1 - s) / (ts * ts), (3 * s - 2) / (ts * ts), (-3 * s + 1) / (ts * ts), s / (ts * ts);
    return P.block(0, k, 2, 4) * w;
  }
  // Largest speed and acceleration (norms, as the feasibility cost) of the control polygon
  // over the limits, as checkFeasibility's ratio; true when within limit * (1 + tolerance).
  bool feasible(double max_vel, double max_acc, double tolerance, double &ratio) const {
    double mv = -1.0, ma = -1.0;
    bool ok = true;
    const double vl = max_vel * (1 + tolerance) + 1e-4, al = max_acc * (1 + tolerance) + 1e-4;
    for (int i = 0; i + 1 < P.cols(); i++) {
      const double v = ((P.col(i + 1) - P.col(i)) / ts).norm();
      if (v > vl) ok = false, mv = std::max(mv, v);
    }
    for (int i = 0; i + 2 < P.cols(); i++) {
      const double a = ((P.col(i + 2) - 2 * P.col(i + 1) + P.col(i)) / (ts * ts)).norm();
      if (a > al) ok = false, ma = std::max(ma, a);
    }
    ratio = std::max(mv / max_vel, std::sqrt(std::abs(ma) / max_acc));
    return ok;
  }
};

// Control points (2, K + 2) whose spline passes through `pts` at multiples of ts with the
// given start/end velocity and acceleration (v0, v1, a0, a1), least squares.
Eigen::MatrixXd parameterize(double ts, const std::vector<Eigen::Vector2d> &pts, const Eigen::Vector2d derivs[4]) {
  const int K = static_cast<int>(pts.size());
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(K + 4, K + 2);
  const Eigen::RowVector3d prow(1, 4, 1), vrow(-1, 0, 1), arow(1, -2, 1);
  for (int i = 0; i < K; ++i) A.block(i, i, 1, 3) = prow / 6.0;
  A.block(K, 0, 1, 3) = vrow / (2.0 * ts);
  A.block(K + 1, K - 1, 1, 3) = vrow / (2.0 * ts);
  A.block(K + 2, 0, 1, 3) = arow / (ts * ts);
  A.block(K + 3, K - 1, 1, 3) = arow / (ts * ts);
  Eigen::MatrixXd b(K + 4, 2);
  for (int i = 0; i < K; ++i) b.row(i) = pts[i].transpose();
  for (int i = 0; i < 4; ++i) b.row(K + i) = derivs[i].transpose();
  const auto qr = A.colPivHouseholderQr();
  return qr.solve(b).transpose();
}

// Quintic p(t) on [0, T] with position, velocity and acceleration given at both ends.
struct Quintic {
  Eigen::Matrix<double, 2, 6> c;
  Quintic(Eigen::Vector2d p0, Eigen::Vector2d v0, Eigen::Vector2d a0, Eigen::Vector2d p1, Eigen::Vector2d v1,
          Eigen::Vector2d a1, double T) {
    const Eigen::Vector2d dp = p1 - p0;
    c.col(0) = p0;
    c.col(1) = v0;
    c.col(2) = a0 / 2;
    c.col(3) = (20 * dp - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T * T) / (2 * std::pow(T, 3));
    c.col(4) = (-30 * dp + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T * T) / (2 * std::pow(T, 4));
    c.col(5) = (12 * dp - 6 * (v1 + v0) * T + (a1 - a0) * T * T) / (2 * std::pow(T, 5));
  }
  Eigen::Vector2d at(double t, int d = 0) const {
    Eigen::Vector2d r = Eigen::Vector2d::Zero();
    for (int k = d; k < 6; k++) {
      double f = 1;
      for (int j = 0; j < d; j++) f *= k - j;
      r += c.col(k) * f * std::pow(t, k - d);
    }
    return r;
  }
};

// dyn_a_star.cpp's AstarSearch on the plane: the cheapest 8-connected way from a to b whose
// every cell the body passes is free, facing its step (atan2(dj, di)) -- a turn in place there
// -- or where the way has been heading over its last HEADING_CELLS cells, and before that
// `start_yaw` when it is given (the robot's heading), else from a to b: the step's eight
// directions alone turn a long body 45 deg for a one-cell jog off a wall it lies along. A start (judged where it is) or end the body occupies so is first moved back
// from b / on past it, a cell at a time, until free (ConvertToIndexAndAdjustStartEndPoints) -- the end
// judged facing from a to b, or, given `goal_yaw`, facing that as well: it is then got to facing
// either (the turn there unchecked: the way is a first guess). Empty when there is none
// within max_expand, or when moving an end runs off the grid. `virtual_layer` adds a free ring one
// cell wide round the grid, the body free where it is off the grid -- the paper's hypothesis
// way for a target the grid holds no way to (Sec. V-C); the cells of the way in the ring
// are outside the grid.
//
// Given `start_yaw`, each cell also keeps the heading the robot has there (its last step), and a
// step TURN_CHECK_RAD or more off it is a turn in place in the cell it leaves: taken only when
// the body's circles stay clear all the way round (Spin), the robot then facing the step.
// From TURN_ABOUT_RAD on it turns about, which a B-spline cannot follow: `turns` gets the index
// of every way point it turns about in (0: the start). A right-angle step is one on every
// platform: rounding alone must not decide it.
constexpr int HEADING_CELLS = 4;
constexpr double TURN_CHECK_RAD = 3 * M_PI / 8;   // a one-cell jog (45 deg) is no turn in place
constexpr double TURN_ABOUT_RAD = M_PI / 2;
constexpr double SWEEP_STEP_RAD = 5 * M_PI / 180;

constexpr int SWEEP_N = 72;   // 2 pi / SWEEP_STEP_RAD

// Inputs differ by at most 2 pi here: no trigonometry on the A*'s inner loop.
double wrap_angle(double a) {
  if (a > M_PI) a -= 2 * M_PI;
  if (a < -M_PI) a += 2 * M_PI;
  return a;
}

// Turns in place at one point, its neighbours' share: clear for a whole turn when the point is
// clear by the circles' reach (the distance changes by at most the way moved, a cell more for the
// interpolation) -- most points are --, else the body's clearance at headings on a SWEEP_STEP_RAD
// lattice, each worked out once.
struct Spin {
  const Grid &g;
  const Body &b;
  Eigen::Vector2d p;
  bool outside_free;
  int whole = -1;
  std::array<signed char, SWEEP_N> lattice;

  Spin(const Grid &g, const Body &b, const Eigen::Vector2d &p, bool outside_free)
      : g(g), b(b), p(p), outside_free(outside_free) {
    lattice.fill(-1);
  }

  // From `from` (where the body stands clear) to `to`, the short way round.
  bool clear(double from, double to) {
    if (whole < 0) {
      whole = g.inside(p) && g.at(p) >= b.reach() + b.r + b.margin + g.res;
    }
    if (whole) return true;
    const double end = from + wrap_angle(to - from);
    const int lo = static_cast<int>(std::ceil(std::min(from, end) / SWEEP_STEP_RAD));
    const int hi = static_cast<int>(std::floor(std::max(from, end) / SWEEP_STEP_RAD));
    for (int k = lo; k <= hi; k++) {
      signed char &o = lattice[((k % SWEEP_N) + SWEEP_N) % SWEEP_N];
      if (o < 0) o = occupied(g, b, p, k * SWEEP_STEP_RAD, outside_free);
      if (o) return false;
    }
    return !occupied(g, b, p, to, outside_free);
  }
};

std::vector<Eigen::Vector2d> grid_astar(const Grid &g, const Body &body, Eigen::Vector2d a, Eigen::Vector2d b,
                                        int max_expand, bool virtual_layer = false,
                                        double start_yaw = std::numeric_limits<double>::quiet_NaN(),
                                        double goal_yaw = std::numeric_limits<double>::quiet_NaN(),
                                        std::vector<int> *turns = nullptr) {
  std::vector<Eigen::Vector2d> out;
  const int ring = virtual_layer ? 1 : 0;
  const int W = g.nx + 2 * ring, H = g.ny + 2 * ring;   // cells, ring included
  Eigen::Vector2d dir = b - a;
  if (dir.norm() < 1e-9) return out;
  const double path_yaw = std::atan2(dir(1), dir(0));
  dir.normalize();
  // Cell (i, j) of the ringed grid is grid cell (i - ring, j - ring).
  auto idx = [&](const Eigen::Vector2d &p, int &i, int &j) {
    i = static_cast<int>(std::floor((p(0) - g.ox) / g.res)) + ring;
    j = static_cast<int>(std::floor((p(1) - g.oy) / g.res)) + ring;
    return i >= 0 && i < W && j >= 0 && j < H;
  };
  auto centre = [&](int i, int j) {
    return Eigen::Vector2d(g.ox + (i - ring + 0.5) * g.res, g.oy + (j - ring + 0.5) * g.res);
  };
  auto in_ring = [&](int i, int j) { return i < ring || j < ring || i >= W - ring || j >= H - ring; };
  auto occ = [&](int i, int j, double yaw) { return !in_ring(i, j) && occupied(g, body, centre(i, j), yaw, virtual_layer); };
  const double yaw0 = std::isfinite(start_yaw) ? std::atan2(std::sin(start_yaw), std::cos(start_yaw)) : path_yaw;
  int si, sj, gi, gj;
  if (!idx(a, si, sj) || in_ring(si, sj) || !idx(b, gi, gj)) return out;
  // The start where it is, not its cell's centre: a body pressed to an obstacle is free by
  // less than the half cell between them.
  while (occupied(g, body, a, yaw0, virtual_layer)) {
    a -= dir * g.res;
    if (!idx(a, si, sj) || in_ring(si, sj)) return out;
  }
  const bool end_yaw = std::isfinite(goal_yaw);
  while (occ(gi, gj, path_yaw) && !(end_yaw && !occ(gi, gj, goal_yaw))) {
    b += dir * g.res;
    if (!idx(b, gi, gj)) return out;
  }
  const int s = si * H + sj, goal = gi * H + gj;
  const size_t n = static_cast<size_t>(W) * H;
  std::vector<double> cost(n, std::numeric_limits<double>::infinity());
  std::vector<int> parent(n, -1);
  std::vector<char> closed(n, 0), about(n, 0);
  std::vector<double> head(n, yaw0);
  const bool turn_checked = std::isfinite(start_yaw);
  // Where the way stood HEADING_CELLS cells before `cur`; short of that, the start, set back
  // along yaw0 by the cells missing.
  auto anchor = [&](int cur) {
    int k = 0;
    while (k < HEADING_CELLS && parent[cur] != -1) cur = parent[cur], k++;
    return Eigen::Vector2d(centre(cur / H, cur % H) -
                           (HEADING_CELLS - k) * g.res * Eigen::Vector2d(std::cos(yaw0), std::sin(yaw0)));
  };
  auto h = [&](int i, int j) {
    const double dx = std::abs(i - gi), dy = std::abs(j - gj);
    return (std::max(dx, dy) + (std::sqrt(2.0) - 1.0) * std::min(dx, dy)) * g.res;
  };
  // Without the ring, the grid's outermost cells are off limits, as the original's pool's.
  const int lo = virtual_layer ? 0 : 1, hi_i = virtual_layer ? W : W - 1, hi_j = virtual_layer ? H : H - 1;
  using Node = std::pair<double, int>;
  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> q;
  cost[s] = 0;
  q.push({h(si, sj), s});
  int expanded = 0;
  while (!q.empty() && expanded < max_expand) {
    const int cur = q.top().second;
    q.pop();
    if (closed[cur]) continue;
    closed[cur] = 1;
    expanded++;
    if (cur == goal) break;
    const int ci = cur / H, cj = cur % H;
    const Eigen::Vector2d from = anchor(cur);
    Spin spin(g, body, cur == s ? a : centre(ci, cj), virtual_layer);
    for (int di = -1; di <= 1; di++)
      for (int dj = -1; dj <= 1; dj++) {
        if (!di && !dj) continue;
        const int i = ci + di, j = cj + dj;
        if (i < lo || i >= hi_i || j < lo || j >= hi_j) continue;
        const int nb = i * H + j;
        if (closed[nb]) continue;
        const Eigen::Vector2d d = centre(i, j) - from;
        static const double STEP_YAW[3][3] = {{-3 * M_PI / 4, M_PI, 3 * M_PI / 4},
                                              {-M_PI / 2, 0.0, M_PI / 2},
                                              {-M_PI / 4, 0.0, M_PI / 4}};
        const double step = STEP_YAW[di + 1][dj + 1];
        const double turn = turn_checked ? std::abs(wrap_angle(step - head[cur])) : 0.0;
        const bool goal_faced = nb == goal && end_yaw && !occ(i, j, goal_yaw);
        // The heading the body passed with: the way's over its last cells while that is near
        // the step (not just after a turn about), else the step's.
        double yaw = step;
        if (turn >= TURN_CHECK_RAD) {
          if ((occ(i, j, step) && !goal_faced) || !spin.clear(head[cur], step)) continue;
        } else {
          const double along = std::atan2(d(1), d(0));
          const bool along_free = !occ(i, j, along);
          if (!along_free && occ(i, j, step) && !goal_faced) continue;
          // The step's own heading only where the body holds it: else the way's, which passed.
          if (along_free && (std::abs(wrap_angle(along - step)) < TURN_CHECK_RAD || occ(i, j, step))) yaw = along;
        }
        const double c = cost[cur] + std::hypot(di, dj) * g.res;
        if (c < cost[nb]) {
          cost[nb] = c, parent[nb] = cur, head[nb] = yaw, about[nb] = turn > TURN_ABOUT_RAD - 1e-6;
          q.push({c + h(i, j), nb});
        }
      }
  }
  if (!closed[goal]) return out;
  std::vector<int> ids;
  for (int c = goal; c != -1; c = parent[c]) ids.push_back(c);
  std::reverse(ids.begin(), ids.end());
  for (size_t k = 0; k < ids.size(); k++) {
    out.push_back(centre(ids[k] / H, ids[k] % H));
    if (turns && k > 0 && about[ids[k]]) turns->push_back(static_cast<int>(k) - 1);
  }
  return out;
}

struct Params {
  double max_vel, max_acc, ctrl_pt_dist, dist0, lambda_smooth, lambda_collision, lambda_feasibility,
      lambda_fitness, feasibility_tolerance, vel_tolerance, acc_tolerance, lambda_body, body_clear, lambda_dyn,
      dyn_margin;
  int astar_max_expand;
};

// The movers' forecasts: at `times` (S,), from now, each mover's centre (K, S, 2) and disc
// radius (K, S). Empty when there are none.
struct Movers {
  std::vector<double> times;
  std::vector<std::vector<Eigen::Vector2d>> centre;
  std::vector<std::vector<double>> radius;
  // Mover k's centre and radius at time t, linear between forecast times; false past the last.
  bool at(size_t k, double t, Eigen::Vector2d &c, double &r) const {
    if (times.empty() || t > times.back() || t < times.front()) return false;
    size_t j = std::upper_bound(times.begin(), times.end(), t) - times.begin();
    if (j >= times.size()) j = times.size() - 1;
    const size_t i = j > 0 ? j - 1 : 0;
    const double a = times[j] > times[i] ? (t - times[i]) / (times[j] - times[i]) : 0.0;
    c = (1 - a) * centre[k][i] + a * centre[k][j];
    r = (1 - a) * radius[k][i] + a * radius[k][j];
    return true;
  }
};

using Clock = std::chrono::steady_clock;

enum StopType { DONT_STOP, STOP_FOR_REBOUND, STOP_FOR_ERROR };

// bspline_optimizer.cpp's BsplineOptimizer, on the plane.
struct Optimizer {
  const Grid &g;
  const Body &body;
  const Params &pp;
  Movers movers;
  Eigen::MatrixXd P;   // (2, N)
  double ts = 0, new_lambda2 = 0, lambda4 = 0;
  std::vector<std::vector<Eigen::Vector2d>> base, dir;
  std::vector<char> flag_temp;
  std::vector<Eigen::Vector2d> ref_pts;
  StopType force_stop = DONT_STOP;
  int iter_num = 0, rebounds = 0, restarts = 0;
  Clock::time_point deadline = Clock::time_point::max();
  bool late() const { return Clock::now() > deadline; }
  bool debug = false;
  std::vector<std::vector<Eigen::Vector2d>> ways;   // every A* way rebound took, when debug

  Optimizer(const Grid &g_, const Body &b_, const Params &p_) : g(g_), body(b_), pp(p_) {}

  int size() const { return static_cast<int>(P.cols()); }
  // Eq. 2's yaw at control point `id`, from its neighbours; where they coincide (the fixed
  // end of a trajectory coming to rest), the nearest stretch before it that moves, else after.
  double cp_yaw(int id) const {
    const int N = size();
    if (N <= 1) return 0.0;
    const Eigen::Vector2d d = P.col(std::min(N - 1, id + 1)) - P.col(std::max(0, id - 1));
    if (d.squaredNorm() >= 1e-8) return std::atan2(d(1), d(0));
    for (int j = std::min(id, N - 1); j >= 1; --j)
      if ((P.col(j) - P.col(j - 1)).squaredNorm() >= 1e-8) return segment_yaw(P.col(j - 1), P.col(j));
    for (int j = id + 1; j < N; ++j)
      if ((P.col(j) - P.col(j - 1)).squaredNorm() >= 1e-8) return segment_yaw(P.col(j - 1), P.col(j));
    return 0.0;
  }
  bool occ(const Eigen::Vector2d &p, double yaw) const { return occupied(g, body, p, yaw); }

  // From A* way `path` around segment (in_id, out_id), p-v pairs for the control points
  // strictly inside it, then carried to the rest of [first, last]; step 1..3 of both
  // initControlPoints and check_collision_and_rebound.
  void assign_pairs(const std::vector<Eigen::Vector2d> &path, int in_id, int out_id, int first, int last) {
    for (int j = first; j <= last; ++j) flag_temp[j] = false;
    int got = -1;
    auto cross = [&](const Eigen::Vector2d &law, const Eigen::Vector2d &at, Eigen::Vector2d &hit) {
      int a_id = static_cast<int>(path.size()) / 2, last_id;
      double val = (path[a_id] - at).dot(law), last_val = val;
      while (a_id >= 0 && a_id < static_cast<int>(path.size())) {
        last_id = a_id;
        a_id += val >= 0 ? -1 : 1;
        if (a_id < 0 || a_id >= static_cast<int>(path.size())) break;
        val = (path[a_id] - at).dot(law);
        if (val * last_val <= 0 && (std::abs(val) > 0 || std::abs(last_val) > 0)) {
          const double denom = law.dot(path[a_id] - path[last_id]);
          if (std::abs(denom) < 1e-8) return false;
          hit = path[a_id] + (path[a_id] - path[last_id]) * (law.dot(at - path[a_id]) / denom);
          return true;
        }
      }
      return false;
    };
    for (int j = in_id + 1; j < out_id; ++j) {
      const Eigen::Vector2d law = P.col(j + 1) - P.col(j - 1);
      Eigen::Vector2d hit;
      if (!cross(law, P.col(j), hit)) continue;
      const double length = (hit - P.col(j)).norm();
      if (length <= 1e-5) continue;
      got = j;
      flag_temp[j] = true;
      for (double a = length; a >= 0.0; a -= g.res) {
        const Eigen::Vector2d pt = (a / length) * hit + (1 - a / length) * P.col(j);
        const bool o = occ(pt, cp_yaw(j));
        if (o || a < g.res) {
          const double aa = o ? a + g.res : a;
          base[j].push_back((aa / length) * hit + (1 - aa / length) * P.col(j));
          dir[j].push_back((hit - P.col(j)).normalized());
          break;
        }
      }
    }
    // A segment of one interval: the control points may lie outside the A* way.
    if (out_id - in_id == 1) {
      const Eigen::Vector2d law = P.col(out_id) - P.col(in_id), mid = (P.col(out_id) + P.col(in_id)) / 2;
      Eigen::Vector2d hit;
      if (cross(law, mid, hit) && (hit - mid).norm() > 0.01) {
        flag_temp[in_id] = true;
        base[in_id].push_back(P.col(in_id));
        dir[in_id].push_back((hit - mid).normalized());
        got = in_id;
      }
    }
    if (got < 0) return;
    for (int j = got + 1; j <= last; ++j)
      if (!flag_temp[j] && !base[j - 1].empty()) base[j].push_back(base[j - 1].back()), dir[j].push_back(dir[j - 1].back());
    for (int j = got - 1; j >= first; --j)
      if (!flag_temp[j] && !base[j + 1].empty()) base[j].push_back(base[j + 1].back()), dir[j].push_back(dir[j + 1].back());
  }

  // initControlPoints: the initial polygon's colliding stretches (the closer 2/3), an A* way
  // around each, and p-v pairs from it.
  void init_control_points(bool first) {
    const int N = size();
    if (first) {
      base.assign(N, {});
      dir.assign(N, {});
      flag_temp.assign(N, 0);
    }
    constexpr int ENOUGH_INTERVAL = 2;
    const double span = (P.col(0) - P.col(N - 1)).norm() / (N - 1);
    const double step = span > 1e-9 ? g.res / span / 2 : 1.0;
    int in_id = -1, out_id = -1, same = ENOUGH_INTERVAL + 1;
    std::vector<std::pair<int, int>> segs;
    bool last_occ = false, got_start = false, got_end = false, got_end_maybe = false;
    const int i_end = N - ORDER - (N - 2 * ORDER) / 3;
    for (int i = ORDER; i <= i_end; ++i)
      for (double a = 1.0; a >= 0.0; a -= step) {
        const Eigen::Vector2d pt = a * P.col(i - 1) + (1 - a) * P.col(i);
        const bool o = occ(pt, (P.col(i) - P.col(i - 1)).squaredNorm() >= 1e-8 ? segment_yaw(P.col(i - 1), P.col(i))
                                                                                : cp_yaw(i));
        if (o && !last_occ) {
          if (same > ENOUGH_INTERVAL || i == ORDER) in_id = i - 1, got_start = true;
          same = 0;
          got_end_maybe = false;
        } else if (!o && last_occ) {
          out_id = i;
          got_end_maybe = true;
          same = 0;
        } else {
          ++same;
        }
        if (got_end_maybe && (same > ENOUGH_INTERVAL || i == N - ORDER)) got_end_maybe = false, got_end = true;
        last_occ = o;
        if (got_start && got_end) {
          got_start = got_end = false;
          if (in_id >= 0 && out_id >= in_id && out_id < N) segs.push_back({in_id, out_id});
        }
      }
    std::vector<std::vector<Eigen::Vector2d>> paths;
    for (auto &s : segs) {
      auto path = grid_astar(g, body, P.col(s.first), P.col(s.second), pp.astar_max_expand);
      if (path.size() < 2) break;   // as the original: stop at the first failure
      paths.push_back(path);
      if (debug) ways.push_back(path);
    }
    // The original widens each stretch to a minimum share of the points, a share of zero.
    for (size_t i = 0; i < paths.size(); i++)
      assign_pairs(paths[i], segs[i].first, segs[i].second, segs[i].first, segs[i].second);
  }

  // check_collision_and_rebound: control points newly in an obstacle (and outside every pair
  // they hold) get pairs from an A* way around their stretch; true when any did.
  bool check_collision_and_rebound() {
    const int N = size(), end_idx = N - ORDER;
    std::vector<std::pair<int, int>> segs;
    bool fresh = false;
    const int i_end = end_idx - (end_idx - ORDER) / 3;
    for (int i = ORDER - 1; i <= i_end; ++i) {
      bool o = occ(P.col(i), cp_yaw(i));
      if (o)
        for (size_t k = 0; k < dir[i].size(); ++k)
          if ((P.col(i) - base[i][k]).dot(dir[i][k]) < g.res) {
            o = false;
            break;
          }
      if (!o) continue;
      fresh = true;
      int j, in_id = 0, out_id = -1;
      for (j = i - 1; j >= 0; --j)
        if (!occ(P.col(j), cp_yaw(j))) {
          in_id = j;
          break;
        }
      for (j = i + 1; j < N; ++j)
        if (!occ(P.col(j), cp_yaw(j))) {
          out_id = j;
          break;
        }
      if (j >= N) {   // the end in an obstacle
        force_stop = STOP_FOR_ERROR;
        return false;
      }
      i = j + 1;
      segs.push_back({in_id, out_id});
    }
    if (!fresh) return false;
    std::vector<std::vector<Eigen::Vector2d>> paths;
    for (size_t i = 0; i < segs.size(); ++i) {
      auto path = grid_astar(g, body, P.col(segs[i].first), P.col(segs[i].second), pp.astar_max_expand);
      if (path.size() >= 2) {
        paths.push_back(path);
        if (debug) ways.push_back(path);
      } else if (i + 1 < segs.size()) {   // merge it with the next
        segs[i].second = segs[i + 1].second;
        segs.erase(segs.begin() + i + 1);
        --i;
      } else {
        segs.erase(segs.begin() + i);
        --i;
      }
    }
    for (size_t i = 0; i < segs.size() && i < paths.size(); ++i)
      assign_pairs(paths[i], segs[i].first, segs[i].second, segs[i].first, segs[i].second);
    force_stop = STOP_FOR_REBOUND;
    return true;
  }

  void smoothness(double &cost, Eigen::MatrixXd &grad) const {
    cost = 0;
    for (int i = 0; i + 3 < size(); i++) {
      const Eigen::Vector2d jerk = P.col(i + 3) - 3 * P.col(i + 2) + 3 * P.col(i + 1) - P.col(i);
      cost += jerk.squaredNorm();
      const Eigen::Vector2d t = 2.0 * jerk;
      grad.col(i) += -t;
      grad.col(i + 1) += 3.0 * t;
      grad.col(i + 2) += -3.0 * t;
      grad.col(i + 3) += t;
    }
  }

  void distance(double &cost, Eigen::MatrixXd &grad, double smooth_cost) {
    cost = 0;
    const double dem = pp.dist0, a = 3 * dem, b = -3 * dem * dem, c = dem * dem * dem;
    force_stop = DONT_STOP;
    if (late()) {   // out of the frame's budget: cancel, as an error does
      force_stop = STOP_FOR_ERROR;
      return;
    }
    if (iter_num > 3 && smooth_cost / (size() - 2 * ORDER) < 0.1) check_collision_and_rebound();
    for (int i = ORDER; i < size() - ORDER; ++i)
      for (size_t j = 0; j < dir[i].size(); ++j) {
        const double err = pp.dist0 - (P.col(i) - base[i][j]).dot(dir[i][j]);
        if (err < 0) continue;
        if (err < dem) {
          cost += err * err * err;
          grad.col(i) += -3.0 * err * err * dir[i][j];
        } else {
          cost += a * err * err + b * err + c;
          grad.col(i) += -(2.0 * a * err + b) * dir[i][j];
        }
      }
  }

  // The paper's Eq. 13: max(|V| - v_max, 0)^2 + max(|A| - a_max, 0)^2 over the velocity and
  // acceleration control points -- their norms, where the released code limits each axis
  // (and lets a diagonal reach sqrt(2) times the limit). The velocity term keeps the code's
  // 1 / ts^2 scaling against the acceleration's.
  // Not in SCAN: the body's circles at each free control point, facing its Eq. 2 yaw, held
  // radius + margin + body_clear off the obstacles on the distance grid, with the rebound
  // term's penalty (cubic, then quadratic past body_clear). Rebound moves a control point
  // only, while what collides is the circles that point's yaw swings out -- 0.41 m each way
  // on a B2: through the yaw, the gradient reaches the neighbours that set it.
  void body_cost(double &cost, Eigen::MatrixXd &grad) const {
    cost = 0;
    if (pp.lambda_body <= 0) return;
    const double dem = std::max(pp.body_clear, 1e-3), a = 3 * dem, b = -3 * dem * dem, c3 = dem * dem * dem;
    const double need = body.r + body.margin + pp.body_clear;
    for (int i = ORDER; i < size() - ORDER; ++i) {
      const Eigen::Vector2d d = P.col(i + 1) - P.col(i - 1);
      const double dn2 = d.squaredNorm();
      const double yaw = dn2 >= 1e-8 ? std::atan2(d(1), d(0)) : cp_yaw(i);
      const Eigen::Vector2d u(std::cos(yaw), std::sin(yaw)), n(-u(1), u(0));
      const Eigen::Vector2d dyaw_dd = dn2 >= 1e-8 ? Eigen::Vector2d(Eigen::Vector2d(-d(1), d(0)) / dn2) : Eigen::Vector2d(0, 0);
      for (int k = 0; k < body.size(); k++) {
        Eigen::Vector2d gs;
        const double e = need - g.at(centre(body, k, P.col(i), u), &gs);
        if (e <= 0) continue;
        double de;
        if (e < dem) cost += e * e * e, de = 3 * e * e;
        else cost += a * e * e + b * e + c3, de = 2 * a * e + b;
        const Eigen::Vector2d gc = -de * gs;           // d cost / d circle centre
        grad.col(i) += gc;
        const double gyaw = gc.dot(body.off(k, 0) * n - body.off(k, 1) * u);   // d cost / d yaw
        grad.col(i + 1) += gyaw * dyaw_dd;
        grad.col(i - 1) -= gyaw * dyaw_dd;
      }
    }
  }

  // FAPP's time-varying cost on the movers (Lu et al., TRO 2025; poly_traj_optimizer.cpp's
  // objects term), on a B-spline: control point i rules the time (i - 1) ts; there the body's
  // circles, facing its yaw as in body_cost, are held the mover's forecast radius + a circle's
  // + dyn_margin off where the mover will be then (its tracker's constant-velocity mean, the
  // radius grown with its uncertainty -- the paper's adaptive covariance, which FAPP's code
  // replaces with a fixed 1.4 m). The penalty is the rebound term's; the knot spacing is
  // fixed here, so time takes no gradient.
  void dyn_cost(double &cost, Eigen::MatrixXd &grad) const {
    cost = 0;
    if (pp.lambda_dyn <= 0 || movers.centre.empty()) return;
    const double dem = 0.1, a = 3 * dem, b = -3 * dem * dem, c3 = dem * dem * dem;
    for (int i = ORDER; i < size() - ORDER; ++i) {
      const double t = (i - 1) * ts;
      const Eigen::Vector2d d = P.col(i + 1) - P.col(i - 1);
      const double dn2 = d.squaredNorm();
      const double yaw = dn2 >= 1e-8 ? std::atan2(d(1), d(0)) : cp_yaw(i);
      const Eigen::Vector2d u(std::cos(yaw), std::sin(yaw)), n(-u(1), u(0));
      const Eigen::Vector2d dyaw_dd = dn2 >= 1e-8 ? Eigen::Vector2d(Eigen::Vector2d(-d(1), d(0)) / dn2) : Eigen::Vector2d(0, 0);
      for (size_t k = 0; k < movers.centre.size(); k++) {
        Eigen::Vector2d m;
        double r;
        if (!movers.at(k, t, m, r)) continue;
        for (int c = 0; c < body.size(); c++) {
          const Eigen::Vector2d off = centre(body, c, P.col(i), u) - m;
          const double dist = off.norm();
          const double e = r + body.r + pp.dyn_margin - dist;
          if (e <= 0 || dist < 1e-9) continue;
          double de;
          if (e < dem) cost += e * e * e, de = 3 * e * e;
          else cost += a * e * e + b * e + c3, de = 2 * a * e + b;
          const Eigen::Vector2d gc = -de * off / dist;
          grad.col(i) += gc;
          const double gyaw = gc.dot(body.off(c, 0) * n - body.off(c, 1) * u);
          grad.col(i + 1) += gyaw * dyaw_dd;
          grad.col(i - 1) -= gyaw * dyaw_dd;
        }
      }
    }
  }

  void feasibility(double &cost, Eigen::MatrixXd &grad) const {
    cost = 0;
    const double ts_inv2 = 1 / ts / ts;
    for (int i = 0; i + 1 < size(); i++) {
      const Eigen::Vector2d v = (P.col(i + 1) - P.col(i)) / ts;
      const double c = v.norm(), e = c - pp.max_vel;
      if (e <= 0) continue;
      cost += e * e * ts_inv2;
      const Eigen::Vector2d g = 2 * e * v / c / ts * ts_inv2;
      grad.col(i) -= g;
      grad.col(i + 1) += g;
    }
    for (int i = 0; i + 2 < size(); i++) {
      const Eigen::Vector2d acc = (P.col(i + 2) - 2 * P.col(i + 1) + P.col(i)) * ts_inv2;
      const double c = acc.norm(), e = c - pp.max_acc;
      if (e <= 0) continue;
      cost += e * e;
      const Eigen::Vector2d g = 2 * e * acc / c * ts_inv2;
      grad.col(i) += g;
      grad.col(i + 1) -= 2 * g;
      grad.col(i + 2) += g;
    }
  }

  // |x.v|^2 / 25 + |x x v|^2 of each knot point's offset x from its reference, v the
  // reference's direction: free along the way, held across it.
  void fitness(double &cost, Eigen::MatrixXd &grad) const {
    cost = 0;
    const double a2 = 25, b2 = 1;
    for (int i = ORDER - 1; i < size() - ORDER + 1; ++i) {
      const Eigen::Vector2d x = (P.col(i - 1) + 4 * P.col(i) + P.col(i + 1)) / 6.0 - ref_pts[i - 1];
      const Eigen::Vector2d v = (ref_pts[i] - ref_pts[i - 2]).normalized();
      const double xdv = x.dot(v), xcv = x(0) * v(1) - x(1) * v(0);
      cost += xdv * xdv / a2 + xcv * xcv / b2;
      const Eigen::Vector2d df = 2 * xdv / a2 * v + 2 / b2 * xcv * Eigen::Vector2d(v(1), -v(0));
      grad.col(i - 1) += df / 6;
      grad.col(i) += 4 * df / 6;
      grad.col(i + 1) += df / 6;
    }
  }

  static double cost_rebound(void *self, const double *x, double *g, const int n) {
    auto *o = static_cast<Optimizer *>(self);
    std::copy(x, x + n, o->P.data() + 2 * ORDER);
    Eigen::MatrixXd gs = Eigen::MatrixXd::Zero(2, o->size()), gd = gs, gf = gs, gb = gs, gm = gs;
    double fs, fd, ff, fb, fm;
    o->smoothness(fs, gs);
    o->distance(fd, gd, fs);
    o->feasibility(ff, gf);
    o->body_cost(fb, gb);
    o->dyn_cost(fm, gm);
    const Eigen::MatrixXd grad = o->pp.lambda_smooth * gs + o->new_lambda2 * gd + o->pp.lambda_feasibility * gf +
                                 o->pp.lambda_body * gb + o->pp.lambda_dyn * gm;
    std::copy(grad.data() + 2 * ORDER, grad.data() + 2 * ORDER + n, g);
    o->iter_num++;
    return o->pp.lambda_smooth * fs + o->new_lambda2 * fd + o->pp.lambda_feasibility * ff + o->pp.lambda_body * fb +
           o->pp.lambda_dyn * fm;
  }

  static double cost_refine(void *self, const double *x, double *g, const int n) {
    auto *o = static_cast<Optimizer *>(self);
    std::copy(x, x + n, o->P.data() + 2 * ORDER);
    Eigen::MatrixXd gs = Eigen::MatrixXd::Zero(2, o->size()), gt = gs, gf = gs, gb = gs, gm = gs;
    double fs, ft, ff, fb, fm;
    o->smoothness(fs, gs);
    o->fitness(ft, gt);
    o->feasibility(ff, gf);
    o->body_cost(fb, gb);
    o->dyn_cost(fm, gm);
    const Eigen::MatrixXd grad = o->pp.lambda_smooth * gs + o->lambda4 * gt + o->pp.lambda_feasibility * gf +
                                 o->pp.lambda_body * gb + o->pp.lambda_dyn * gm;
    std::copy(grad.data() + 2 * ORDER, grad.data() + 2 * ORDER + n, g);
    o->iter_num++;
    return o->pp.lambda_smooth * fs + o->lambda4 * ft + o->pp.lambda_feasibility * ff + o->pp.lambda_body * fb +
           o->pp.lambda_dyn * fm;
  }

  static int early_exit(void *self, const double *, const double *, const double, const double, const double,
                        const double, int, int, int) {
    auto *o = static_cast<Optimizer *>(self);
    return o->force_stop == STOP_FOR_ERROR || o->force_stop == STOP_FOR_REBOUND;
  }

  // The first time in the closer 2/3 at which the spline's body is occupied, or -1.
  double first_hit() const {
    const Bspline sp{P, ts};
    const double dur = sp.duration();
    const double len = (sp.eval(dur) - sp.eval(0)).norm();
    const double step = len > 1e-6 ? dur / (len / g.res) : dur / 20;
    double yaw = segment_yaw(sp.eval(0), sp.eval(std::min(step, dur)));
    for (double t = 0; t < dur * 2 / 3; t += std::max(step, 1e-3)) {
      const Eigen::Vector2d p = sp.eval(t), q = sp.eval(std::min(t + step, dur));
      if ((q - p).squaredNorm() >= 1e-8) yaw = segment_yaw(p, q);   // at rest: as it was
      if (occ(p, yaw)) return t;
    }
    return -1;
  }

  // rebound_optimize; "" on success, else what failed.
  std::string rebound_optimize() {
    const int n = 2 * (size() - 2 * ORDER);
    new_lambda2 = pp.lambda_collision;
    bool again;
    do {
      again = false;
      iter_num = 0;
      std::vector<double> q(P.data() + 2 * ORDER, P.data() + 2 * ORDER + n);
      lbfgs::lbfgs_parameter_t prm;
      lbfgs::lbfgs_load_default_parameters(&prm);
      prm.mem_size = 16;
      prm.max_iterations = 200;
      prm.g_epsilon = 0.01;
      double fx;
      const int r = lbfgs::lbfgs_optimize(n, q.data(), &fx, cost_rebound, nullptr, early_exit, this, &prm);
      if (r == lbfgs::LBFGS_CONVERGENCE || r == lbfgs::LBFGSERR_MAXIMUMITERATION || r == lbfgs::LBFGS_ALREADY_MINIMIZED ||
          r == lbfgs::LBFGS_STOP) {
        const double t = first_hit();
        if (t < 0) return "";
        if (t <= ts) return "start in an obstacle";
        if (++restarts >= 3) return "still colliding";
        if (late()) return "time budget";
        init_control_points(false);
        new_lambda2 *= 2;
        again = true;
      } else if (r == lbfgs::LBFGSERR_CANCELED && force_stop == STOP_FOR_REBOUND) {
        again = ++rebounds <= 20;
        if (!again) return "too many rebounds";
      } else if (r == lbfgs::LBFGSERR_CANCELED) {
        return late() ? "time budget" : "end in an obstacle";
      } else {
        return "solver " + std::to_string(r);
      }
    } while (again);
    return "";
  }

  // refine_optimize: fit the references, free along them; true when the closer 2/3 is clear.
  bool refine_optimize() {
    const int n = 2 * (size() - 2 * ORDER);
    lambda4 = pp.lambda_fitness;
    std::vector<double> q(P.data() + 2 * ORDER, P.data() + 2 * ORDER + n);
    lbfgs::lbfgs_parameter_t prm;
    lbfgs::lbfgs_load_default_parameters(&prm);
    prm.mem_size = 16;
    prm.max_iterations = 200;
    prm.g_epsilon = 0.001;
    double fx;
    lbfgs::lbfgs_optimize(n, q.data(), &fx, cost_refine, nullptr, nullptr, this, &prm);
    return first_hit() < 0;
  }
};

// The first guess's duration (s) over `dist` (m): from the start speed `v0` up to `vmax` at `a`, on
// at it, and down at `a` to the target's speed `v1` -- the speeds the plan is given, so a walking
// robot heading for a local target it passes at speed is not timed as if it stopped at both ends
// (with a small `a` the stops alone, 2 vmax / a, outlast the way and the plan sags). Too short to
// reach `vmax`: the peak the two ramps meet at; too short for that, a steady change from v0 to v1.
static double first_guess_time(double dist, double v0, double v1, double vmax, double a) {
  v0 = std::min(v0, vmax);
  v1 = std::min(v1, vmax);
  const double ramps = (2 * vmax * vmax - v0 * v0 - v1 * v1) / (2 * a);
  if (ramps <= dist) return (2 * vmax - v0 - v1) / a + (dist - ramps) / vmax;
  const double peak = std::sqrt(a * dist + (v0 * v0 + v1 * v1) / 2);
  if (peak >= std::max(v0, v1)) return (2 * peak - v0 - v1) / a;
  return 2 * dist / (v0 + v1);
}

py::dict plan(const SdfArray &sdf, double ox, double oy, double res, Eigen::Vector2d start_p, Eigen::Vector2d start_v,
              Eigen::Vector2d start_a, Eigen::Vector2d target_p, Eigen::Vector2d target_v, Eigen::MatrixXd circ,
              double circ_r, double margin, py::dict params, bool random_init, int failures, unsigned seed,
              double budget_ms, bool debug, Eigen::MatrixXd init_way, Eigen::VectorXd mover_times,
              py::array_t<double, py::array::c_style | py::array::forcecast> mover_centres, Eigen::MatrixXd mover_radii) {
  const Clock::time_point t_start = Clock::now();
  if (sdf.ndim() != 2) throw std::runtime_error("the distance grid must be 2-D");
  const Grid g{sdf.data(), static_cast<int>(sdf.shape(0)), static_cast<int>(sdf.shape(1)), res, ox, oy};
  const Body body = make_body(circ, circ_r, margin);
  Params pp;
  pp.max_vel = params["max_vel"].cast<double>();
  pp.max_acc = params["max_acc"].cast<double>();
  pp.ctrl_pt_dist = params["ctrl_pt_dist"].cast<double>();
  pp.dist0 = params["dist0"].cast<double>();
  pp.lambda_smooth = params["lambda_smooth"].cast<double>();
  pp.lambda_collision = params["lambda_collision"].cast<double>();
  pp.lambda_feasibility = params["lambda_feasibility"].cast<double>();
  pp.lambda_fitness = params["lambda_fitness"].cast<double>();
  pp.feasibility_tolerance = params["feasibility_tolerance"].cast<double>();
  pp.vel_tolerance = params["vel_tolerance"].cast<double>();
  pp.acc_tolerance = params["acc_tolerance"].cast<double>();
  pp.astar_max_expand = params["astar_max_expand"].cast<int>();
  pp.lambda_body = params.contains("lambda_body") ? params["lambda_body"].cast<double>() : 0.0;
  pp.body_clear = params.contains("body_clear") ? params["body_clear"].cast<double>() : 0.0;
  pp.lambda_dyn = params.contains("lambda_dyn") ? params["lambda_dyn"].cast<double>() : 0.0;
  pp.dyn_margin = params.contains("dyn_margin") ? params["dyn_margin"].cast<double>() : 0.0;
  py::dict out;
  out["ok"] = false;
  auto fail = [&](const std::string &why) {
    out["reason"] = why;
    return out;
  };
  const double dist = (start_p - target_p).norm();
  if (dist < 0.2) return fail("close to the target");

  // STEP 1: the initial path, a quintic (or two, through a random point) sampled every ts, or a
  // given way resampled.
  double ts = dist > 0.1 ? pp.ctrl_pt_dist / pp.max_vel * 1.2 : pp.ctrl_pt_dist / pp.max_vel * 5;
  // Timed to arrive no faster than it starts: from rest it is SCAN's stop-to-stop timing, whose
  // slack a start pressed to a wall needs to leave it; walking, it goes on at its speed.
  const double time = first_guess_time(dist, start_v.norm(), std::min(target_v.norm(), start_v.norm()),
                                       pp.max_vel, pp.max_acc);
  const Eigen::Vector2d zero = Eigen::Vector2d::Zero();
  std::vector<Quintic> pieces;
  if (!random_init) {
    pieces.emplace_back(start_p, start_v, start_a, target_p, target_v, zero, time);
  } else {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    const Eigen::Vector2d d = start_p - target_p, side(-d(1) / d.norm(), d(0) / d.norm());
    const double spread = 0.8 * (-0.978 / (failures + 0.989) + 0.989);
    const Eigen::Vector2d mid = (start_p + target_p) / 2 + u(rng) * dist * spread * side;
    const Eigen::Vector2d v_mid = (target_p - start_p) / time;
    pieces.emplace_back(start_p, start_v, start_a, mid, v_mid, zero, time / 2);
    pieces.emplace_back(mid, v_mid, zero, target_p, target_v, zero, time / 2);
  }
  auto poly = [&](double t, int d) {
    const double half = random_init ? time / 2 : time;
    if (!random_init || t <= half) return pieces[0].at(t, d);
    return pieces[1].at(t - half, d);
  };
  std::vector<Eigen::Vector2d> pts;
  Eigen::Vector2d derivs[4];
  if (init_way.rows() >= 2) {
    // A way given (reach's A* way): its points by arc length every ctrl_pt_dist, from the
    // start to the target, as reboundReplan resamples a previous trajectory -- SCAN's
    // initial path along a reference path (navi_mode 3), here a way round what the
    // polynomial's straight one runs into.
    std::vector<Eigen::Vector2d> way{start_p};
    for (int k = 1; k + 1 < init_way.rows(); k++) way.push_back(init_way.row(k).transpose());
    way.push_back(target_p);
    std::vector<double> arc{0.0};
    for (size_t k = 1; k < way.size(); k++) arc.push_back(arc.back() + (way[k] - way[k - 1]).norm());
    double spacing = pp.ctrl_pt_dist * 1.5;
    do {
      spacing /= 1.5;
      pts.clear();
      size_t k = 0;
      for (double s_ = 0; s_ < arc.back(); s_ += spacing) {
        while (k + 2 < arc.size() && arc[k + 1] < s_) k++;
        const double seg = std::max(arc[k + 1] - arc[k], 1e-9);
        pts.push_back(way[k] + (way[k + 1] - way[k]) * ((s_ - arc[k]) / seg));
      }
      pts.push_back(target_p);
    } while (pts.size() < 7);
    derivs[0] = start_v, derivs[1] = target_v, derivs[2] = start_a, derivs[3] = zero;
  } else {
    double t_last = 0;
    ts *= 1.5;
    bool too_far;
    do {
      ts /= 1.5;
      pts.clear();
      too_far = false;
      Eigen::Vector2d last = poly(0, 0);
      double t;
      for (t = 0; t < time; t += ts) {
        const Eigen::Vector2d p = poly(t, 0);
        if ((last - p).norm() > pp.ctrl_pt_dist * 1.5) {
          too_far = true;
          break;
        }
        last = p;
        pts.push_back(p);
      }
      t_last = t - ts;
    } while (too_far || pts.size() < 7);
    derivs[0] = poly(0, 1), derivs[1] = target_v, derivs[2] = poly(0, 2), derivs[3] = poly(t_last, 2);
  }

  Optimizer opt(g, body, pp);
  opt.debug = debug;
  if (mover_centres.ndim() == 3 && mover_centres.shape(0) > 0 && mover_times.size() > 0) {
    const auto mc = mover_centres.unchecked<3>();
    opt.movers.times.assign(mover_times.data(), mover_times.data() + mover_times.size());
    for (py::ssize_t k = 0; k < mc.shape(0); k++) {
      std::vector<Eigen::Vector2d> cs;
      std::vector<double> rs;
      for (py::ssize_t j = 0; j < mc.shape(1); j++) cs.emplace_back(mc(k, j, 0), mc(k, j, 1)), rs.push_back(mover_radii(k, j));
      opt.movers.centre.push_back(cs);
      opt.movers.radius.push_back(rs);
    }
  }
  if (budget_ms > 0)
    opt.deadline = t_start + std::chrono::microseconds(static_cast<long long>(budget_ms * 1000));
  opt.P = parameterize(ts, pts, derivs);
  opt.ts = ts;
  opt.init_control_points(true);
  if (debug) out["init_ctrl"] = Eigen::MatrixXd(opt.P.transpose());

  // STEP 2: rebound optimization.
  const std::string why = opt.rebound_optimize();
  if (debug) {
    // (control point index, anchor x, y, direction x, y) of every p-v pair, and the A* ways.
    std::vector<std::array<double, 5>> pairs;
    for (int i = 0; i < opt.size(); i++)
      for (size_t j = 0; j < opt.dir[i].size(); j++)
        pairs.push_back({double(i), opt.base[i][j](0), opt.base[i][j](1), opt.dir[i][j](0), opt.dir[i][j](1)});
    Eigen::MatrixXd pv(pairs.size(), 5);
    for (size_t k = 0; k < pairs.size(); k++)
      for (int c = 0; c < 5; c++) pv(k, c) = pairs[k][c];
    out["pairs"] = pv;
    py::list ways;
    for (auto &w : opt.ways) {
      Eigen::MatrixXd m(w.size(), 2);
      for (size_t k = 0; k < w.size(); k++) m.row(k) = w[k].transpose();
      ways.append(m);
    }
    out["ways"] = ways;
  }
  out["rebounds"] = opt.rebounds;
  out["restarts"] = opt.restarts;
  out["ctrl"] = Eigen::MatrixXd(opt.P.transpose());
  out["ts"] = ts;
  if (!why.empty()) return fail(why);

  // STEP 3: refit to longer times if it breaks the limits.
  Bspline sp{opt.P, ts};
  double ratio;
  if (!sp.feasible(pp.max_vel, pp.max_acc, pp.feasibility_tolerance, ratio)) {
    const double dur = sp.duration() * ratio;
    const int seg = static_cast<int>(opt.P.cols()) - ORDER;
    const double dt = dur / seg;
    std::vector<Eigen::Vector2d> re;
    for (int k = 0; k <= seg; k++) re.push_back(sp.eval(k * dt / ratio));
    opt.P = parameterize(dt, re, derivs);
    opt.ts = ts = dt;
    const Bspline stretched{opt.P, ts};
    opt.ref_pts.clear();
    const double t_step = stretched.duration() / (opt.P.cols() - 3);
    for (double t = 0; t < stretched.duration() + 1e-4; t += t_step) opt.ref_pts.push_back(stretched.eval(t));
    if (!opt.refine_optimize()) return fail("refined into an obstacle");
    sp = Bspline{opt.P, ts};
  }
  const double dur = sp.duration();
  const double dt = std::max(0.01, std::min(0.05, dur / 50.0));
  for (double t = 0; t < dur + 1e-6; t += dt)
    if (sp.eval(t, 1).norm() > pp.max_vel + pp.vel_tolerance || sp.eval(t, 2).norm() > pp.max_acc + pp.acc_tolerance)
      return fail("dynamically infeasible");
  out["ok"] = true;
  out["reason"] = "";
  out["ctrl"] = Eigen::MatrixXd(opt.P.transpose());
  out["ts"] = ts;
  out["duration"] = dur;
  return out;
}

// Whether the body can get from `start` to `target` on the grid, and if not where to head:
// {kind: "in map", point: the way's end -- the target, or past it where the target is
// occupied --, way: that way} when a way inside the grid gets there; {kind: "fallback",
// point: where a hypothesis way through the free ring round the grid leaves it, moved back
// along the way until the body fits inside the grid} when only that way does (the paper's
// dead-end recovery, Sec. V-C: a bounded move toward the grid's edge, which the grid
// follows); {kind: "none"} when neither does. The way starts out facing `start_yaw`, the
// robot's heading, when it is given, and may end facing `goal_yaw` when that is (grid_astar);
// it comes with `turns`, the indices of its points the robot turns about in (0: where it stands).
py::dict reach(const SdfArray &sdf, double ox, double oy, double res, Eigen::Vector2d start, Eigen::Vector2d target,
               Eigen::MatrixXd circ, double circ_r, double margin, int max_expand, double start_yaw,
               double goal_yaw) {
  if (sdf.ndim() != 2) throw std::runtime_error("the distance grid must be 2-D");
  const Grid g{sdf.data(), static_cast<int>(sdf.shape(0)), static_cast<int>(sdf.shape(1)), res, ox, oy};
  const Body body = make_body(circ, circ_r, margin);
  py::dict out;
  std::vector<int> turns;
  auto way = grid_astar(g, body, start, target, max_expand, false, start_yaw, goal_yaw, &turns);
  if (!way.empty()) {
    out["kind"] = "in map";
    out["point"] = way.back();
    Eigen::MatrixXd m(way.size(), 2);
    for (size_t k = 0; k < way.size(); k++) m.row(k) = way[k].transpose();
    out["way"] = m;
    out["turns"] = turns;
    return out;
  }
  way = grid_astar(g, body, start, target, max_expand, true, start_yaw, goal_yaw);
  for (size_t k = 1; k < way.size(); k++)
    if (!g.inside(way[k])) {
      // Back along the way from where it leaves, to the first cell the body fits inside the
      // grid on, facing as the way heads there (grid_astar): at the edge itself a long body
      // hangs off the grid.
      for (size_t j = k - 1; j >= 1; j--) {
        const double yaw = segment_yaw(way[j >= HEADING_CELLS ? j - HEADING_CELLS : 0], way[j]);
        if (!occupied(g, body, way[j], yaw)) {
          out["kind"] = "fallback";
          out["point"] = way[j];
          return out;
        }
      }
      out["kind"] = "none";
      return out;
    }
  if (!way.empty()) {
    out["kind"] = "in map";
    out["point"] = way.back();
    return out;
  }
  out["kind"] = "none";
  return out;
}

// The escape from a standstill SCAN cannot leave: a uniform-cost search over the body's poses,
// a cell and one of 8 headings -- the start's, turned by multiples of 45 deg, so every check is
// at a true heading --, moving ESCAPE_STEP_M forward, back or (`sidestep`) sideways, or turning
// 45 deg in place; a move's circles keep their clearance or, those under it where the move
// starts (a pressed start), get no nearer (keeps). Backing and sidesteps keep the circles on
// cells the camera has seen, each its radius off unseen ones or getting no nearer them
// (`unseen`: the distance to the nearest unseen cell); forward moves may enter unseen cells, as
// SCAN's own do, and turns are swept as reach sweeps them (Spin). Within `radius` of the start.
// A goal is a pose from which grid_astar finds an in-map way to `target` with no turn about past
// its start -- SCAN drives on from there --, facing within a right angle of the target and moved
// or turned from the start; at most `goal_checks` are searched for, the best of those found by
// cost plus ESCAPE_W_ROUTE times the distance to `route` (`others`: the rest, as (poses, moves)). Past `budget_ms` (0: none) it stops
// with what it has, `budget` set. A start that is a goal but for the move is `start`, with
// `way_yaw`: the heading from it toward the way's point HEADING_CELLS cells on.
constexpr double ESCAPE_STEP_M = 0.10;
constexpr int ESCAPE_SAMPLES = 4;   // a move checked every 0.025 m
constexpr int ESCAPE_BINS = 8;
constexpr double ESCAPE_COST_FORWARD = 1.0, ESCAPE_COST_BACK = 1.5, ESCAPE_COST_SIDE = 1.5;   // per m
constexpr double ESCAPE_COST_TURN = 0.15;                                                       // per 45 deg
// A move ending with the circles nearer than ESCAPE_CLEAR_M past their clearance costs up to this more.
constexpr double ESCAPE_CLEAR_M = 0.10, ESCAPE_COST_CLEAR = 0.2;
constexpr double ESCAPE_GOAL_MIN_M = 0.3;
constexpr double ESCAPE_W_ROUTE = 0.5;
constexpr int ESCAPE_GOAL_PASSES = 3;

void check_grids(const SdfArray &sdf, const SdfArray &unseen) {
  if (sdf.ndim() != 2 || unseen.ndim() != 2 || unseen.shape(0) != sdf.shape(0) || unseen.shape(1) != sdf.shape(1))
    throw std::runtime_error("the distance grids must be 2-D and alike");
}

// The distance from `p` to the polyline through `route`'s rows (first two columns), and given
// `nearest`, the polyline's point nearest it.
double to_route(const Eigen::MatrixXd &route, const Eigen::Vector2d &p, Eigen::Vector2d *nearest = nullptr) {
  if (route.rows() == 0) return 0.0;
  Eigen::Vector2d best_q = route.row(0).head<2>().transpose();
  double best = (best_q - p).norm();
  for (int k = 0; k + 1 < route.rows(); k++) {
    const Eigen::Vector2d a = route.row(k).head<2>().transpose(), d = route.row(k + 1).head<2>().transpose() - a;
    const double t = d.squaredNorm() < 1e-12 ? 0.0 : std::clamp((p - a).dot(d) / d.squaredNorm(), 0.0, 1.0);
    const Eigen::Vector2d q = a + t * d;
    if ((q - p).norm() < best) best = (q - p).norm(), best_q = q;
  }
  if (nearest) *nearest = best_q;
  return best;
}

// Whether to_route(route, p) <= r, its segments tried from row `from` on and then those before:
// it stops at the first within r.
bool near_route(const Eigen::MatrixXd &route, const Eigen::Vector2d &p, double r, int from) {
  const int n = static_cast<int>(route.rows());
  if (n < 2) return n == 0 || (route.row(0).head<2>().transpose() - p).norm() <= r;
  for (int i = 0; i + 1 < n; i++) {
    const int k = (from + i) % (n - 1);
    const Eigen::Vector2d a = route.row(k).head<2>().transpose(), d = route.row(k + 1).head<2>().transpose() - a;
    const double t = d.squaredNorm() < 1e-12 ? 0.0 : std::clamp((p - a).dot(d) / d.squaredNorm(), 0.0, 1.0);
    if ((a + t * d - p).norm() <= r) return true;
  }
  return false;
}

py::dict escape(const SdfArray &sdf, const SdfArray &unseen, double ox, double oy, double res, Eigen::Vector3d start,
                Eigen::Vector2d target, Eigen::MatrixXd route, Eigen::MatrixXd circ, double circ_r,
                double margin, double radius, bool sidestep, int max_expand, int goal_checks, int goal_expand,
                double budget_ms) {
  const auto t0 = std::chrono::steady_clock::now();
  auto over = [&] {
    return budget_ms > 0.0 &&
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > budget_ms;
  };
  check_grids(sdf, unseen);
  const Grid g{sdf.data(), static_cast<int>(sdf.shape(0)), static_cast<int>(sdf.shape(1)), res, ox, oy};
  const Grid u{unseen.data(), g.nx, g.ny, res, ox, oy};
  const Body body = make_body(circ, circ_r, margin);
  const double reach_m = body.reach();
  const Eigen::Vector2d p0 = start.head<2>();
  const double yaw0 = start(2);
  py::dict out;
  out["budget"] = false;
  int checks = 0;
  // `way_yaw`, given: the heading from `p` toward the way's point HEADING_CELLS cells on.
  auto drives_on = [&](const Eigen::Vector2d &p, double yaw, double *way_yaw = nullptr) {
    checks++;
    std::vector<int> turns;
    const auto way = grid_astar(g, body, p, target, goal_expand, false, yaw,
                                std::numeric_limits<double>::quiet_NaN(), &turns);
    if (way.empty() || std::any_of(turns.begin(), turns.end(), [](int k) { return k >= 1; })) return false;
    if (way_yaw) {
      const Eigen::Vector2d d = way[std::min<size_t>(HEADING_CELLS, way.size() - 1)] - p;
      *way_yaw = d.norm() < 1e-6 ? yaw : std::atan2(d(1), d(0));
    }
    return true;
  };
  double way_yaw;
  if (drives_on(p0, yaw0, &way_yaw)) {
    out["kind"] = "start";
    out["way_yaw"] = way_yaw;
    out["expanded"] = 0;
    return out;
  }
  auto clearance = [&](const Eigen::Vector2d &p, double yaw) {
    const Eigen::Vector2d f(std::cos(yaw), std::sin(yaw));
    double c = std::numeric_limits<double>::infinity();
    for (int k = 0; k < body.size(); k++) {
      const Eigen::Vector2d q = centre(body, k, p, f);
      c = std::min(c, g.inside(q) ? g.at(q) - circ_r - margin : -1.0);
    }
    return c;
  };
  // keeps for every circle, from `from` to `p` facing `yaw`: a circle under its clearance where
  // the move starts (a pressed start) may get no nearer.
  auto clear_from = [&](const Eigen::Vector2d &p, const Eigen::Vector2d &from, double yaw) {
    const Eigen::Vector2d f(std::cos(yaw), std::sin(yaw));
    for (int k = 0; k < body.size(); k++) {
      const Eigen::Vector2d c0 = centre(body, k, from, f);
      if (!keeps(g, centre(body, k, p, f), circ_r + margin, &c0)) return false;
    }
    return true;
  };
  // seen_circle for every circle, from `from` to `p` facing `yaw`.
  auto seen = [&](const Eigen::Vector2d &p, const Eigen::Vector2d &from, double yaw) {
    const Eigen::Vector2d f(std::cos(yaw), std::sin(yaw));
    for (int k = 0; k < body.size(); k++)
      if (!seen_circle(u, centre(body, k, p, f), centre(body, k, from, f), circ_r)) return false;
    return true;
  };
  // The states: cells of a window round the start, times the headings.
  const int half = static_cast<int>(std::ceil(radius / res)) + 1, side = 2 * half + 1;
  const int ci0 = static_cast<int>(std::floor((p0(0) - ox) / res)) - half;
  const int cj0 = static_cast<int>(std::floor((p0(1) - oy) / res)) - half;
  auto state = [&](const Eigen::Vector2d &p, int k) {
    const int i = static_cast<int>(std::floor((p(0) - ox) / res)), j = static_cast<int>(std::floor((p(1) - oy) / res));
    if (i < 0 || j < 0 || i >= g.nx || j >= g.ny || i - ci0 < 0 || j - cj0 < 0 || i - ci0 >= side || j - cj0 >= side)
      return -1;
    return ((i - ci0) * side + (j - cj0)) * ESCAPE_BINS + k;
  };
  const size_t n = static_cast<size_t>(side) * side * ESCAPE_BINS;
  std::vector<double> cost(n, std::numeric_limits<double>::infinity());
  std::vector<int> parent(n, -1);
  std::vector<char> closed(n, 0), move(n, -1);
  std::vector<Eigen::Vector2d> pose(n);
  static const char *const MOVES[] = {"forward", "back", "left", "right", "turn+", "turn-"};
  using Node = std::pair<double, int>;
  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> q;
  const int s = state(p0, 0);
  if (s < 0) {
    out["kind"] = "none";
    out["expanded"] = 0;
    return out;
  }
  cost[s] = 0.0, pose[s] = p0;
  q.push({0.0, s});
  std::vector<std::pair<double, int>> goals;   // (score, state)
  Eigen::Vector2d unseen_sum = Eigen::Vector2d::Zero();
  int unseen_n = 0, expanded = 0;
  const double free_m = reach_m + circ_r + margin + ESCAPE_STEP_M + res, seen_m = reach_m + circ_r + ESCAPE_STEP_M + res;
  while (!q.empty() && expanded < max_expand) {
    const int cur = q.top().second;
    q.pop();
    if (closed[cur]) continue;
    if (over()) {
      out["budget"] = true;
      break;
    }
    closed[cur] = 1;
    expanded++;
    const int k = cur % ESCAPE_BINS;
    const Eigen::Vector2d p = pose[cur];
    const double yaw = yaw0 + k * M_PI / 4;
    const Eigen::Vector2d to = target - p;
    if (checks < goal_checks && cur != s && ((p - p0).norm() >= ESCAPE_GOAL_MIN_M || k != 0) &&
        std::abs(std::remainder(std::atan2(to(1), to(0)) - yaw, 2 * M_PI)) <= M_PI / 2 && drives_on(p, yaw)) {
      goals.push_back({cost[cur] + ESCAPE_W_ROUTE * to_route(route, p), cur});
      if (static_cast<int>(goals.size()) >= ESCAPE_GOAL_PASSES) break;
    }
    if (checks >= goal_checks) break;
    const Eigen::Vector2d f(std::cos(yaw), std::sin(yaw)), l(-f(1), f(0));
    const bool open = g.inside(p) && g.at(p) >= free_m, all_seen = u.inside(p) && u.at(p) >= seen_m;
    for (int m = 0; m < 4; m++) {
      if (m >= 2 && !sidestep) break;
      const Eigen::Vector2d d = ESCAPE_STEP_M * (m == 0 ? f : m == 1 ? Eigen::Vector2d(-f) : m == 2 ? l : Eigen::Vector2d(-l));
      const Eigen::Vector2d end = p + d;
      if ((end - p0).norm() > radius) continue;
      const int nb = state(end, k);
      if (nb < 0 || closed[nb]) continue;
      bool ok = true, unseen_only = false;
      for (int t = 1; t <= ESCAPE_SAMPLES && ok; t++) {
        const Eigen::Vector2d at = p + d * (static_cast<double>(t) / ESCAPE_SAMPLES);
        if (!open && !clear_from(at, p, yaw)) ok = false;
        else if (m != 0 && !all_seen && !seen(at, p, yaw)) ok = false, unseen_only = true;
      }
      if (!ok) {
        if (unseen_only) unseen_sum += end, unseen_n++;
        continue;
      }
      const double clear = clearance(end, yaw);
      const double c = cost[cur] + ESCAPE_STEP_M * (m == 0 ? ESCAPE_COST_FORWARD : m == 1 ? ESCAPE_COST_BACK : ESCAPE_COST_SIDE) +
                       (clear < ESCAPE_CLEAR_M ? ESCAPE_COST_CLEAR * (ESCAPE_CLEAR_M - clear) / ESCAPE_CLEAR_M : 0.0);
      if (c < cost[nb]) {
        cost[nb] = c, parent[nb] = cur, pose[nb] = end, move[nb] = static_cast<char>(m);
        q.push({c, nb});
      }
    }
    Spin spin(g, body, p, false);
    for (int m = 4; m < 6; m++) {
      const int dk = m == 4 ? 1 : ESCAPE_BINS - 1;
      const int nb = cur - k + (k + dk) % ESCAPE_BINS;
      if (closed[nb] || !spin.clear(yaw, yaw + (m == 4 ? M_PI / 4 : -M_PI / 4))) continue;
      const double c = cost[cur] + ESCAPE_COST_TURN;
      if (c < cost[nb]) {
        cost[nb] = c, parent[nb] = cur, pose[nb] = p, move[nb] = static_cast<char>(m);
        q.push({c, nb});
      }
    }
  }
  out["expanded"] = expanded;
  out["checks"] = checks;
  if (goals.empty()) {
    if (unseen_n) {
      const Eigen::Vector2d d = unseen_sum / unseen_n - p0;
      out["kind"] = "unknown";
      out["look_yaw"] = std::atan2(d(1), d(0));
    } else {
      out["kind"] = "none";
    }
    return out;
  }
  std::sort(goals.begin(), goals.end());
  auto way = [&](int goal) {
    std::vector<int> ids;
    for (int c = goal; c != -1; c = parent[c]) ids.push_back(c);
    std::reverse(ids.begin(), ids.end());
    Eigen::MatrixXd poses(ids.size(), 3);
    std::vector<std::string> moves;
    for (size_t k = 0; k < ids.size(); k++) {
      poses.row(k) << pose[ids[k]](0), pose[ids[k]](1), yaw0 + (ids[k] % ESCAPE_BINS) * M_PI / 4;
      if (k > 0) moves.push_back(MOVES[static_cast<int>(move[ids[k]])]);
    }
    return py::make_tuple(poses, moves);
  };
  const py::tuple best = way(goals[0].second);
  py::list others;
  for (size_t k = 1; k < goals.size(); k++) others.append(way(goals[k].second));
  out["kind"] = "found";
  out["poses"] = best[0];
  out["moves"] = best[1];
  out["others"] = others;   // the next best, best first
  return out;
}

// A step "not forward": more than NOT_FORWARD_RAD off the nose (the camera sees +-41.5 deg) and
// longer than STILL_M -- a held pose or a turn in place is neither.
constexpr double NOT_FORWARD_RAD = M_PI / 4;
constexpr double STILL_M = 1e-3;

// The first of the rows `poses` (S, 3: x, y, heading) the body cannot drive, pose 0 where it
// stands and not judged, and why ("collides", "unseen"); (-1, "") when it can drive them all.
// A pose collides when a circle is short of `r` + `margin` on `g` and nearer than at the pose
// before (keeps: a pressed body may leave or slide along what it touches), or off the grid. A
// not-forward step keeps the escape's seen rule (seen_circle) on `u`, the distance to the
// nearest unseen cell. Poses, not the sweep between them: rows come every traj_dt.
std::pair<int, const char *> rows_fail(const Grid &g, const Grid &u, const Body &body, const Eigen::MatrixXd &poses) {
  for (int k = 1; k < poses.rows(); k++) {
    const Eigen::Vector2d from = poses.row(k - 1).head<2>().transpose(), p = poses.row(k).head<2>().transpose();
    const double yaw0 = poses(k - 1, 2), yaw = poses(k, 2);
    const Eigen::Vector2d f0(std::cos(yaw0), std::sin(yaw0)), f(std::cos(yaw), std::sin(yaw));
    for (int c = 0; c < body.size(); c++) {
      const Eigen::Vector2d c0 = centre(body, c, from, f0);
      if (!keeps(g, centre(body, c, p, f), body.r + body.margin, &c0)) return {k, "collides"};
    }
    const Eigen::Vector2d d = p - from;
    const double mid = yaw0 + 0.5 * wrap_angle(yaw - yaw0);
    if (d.norm() <= STILL_M || d.dot(Eigen::Vector2d(std::cos(mid), std::sin(mid))) >= d.norm() * std::cos(NOT_FORWARD_RAD))
      continue;
    for (int c = 0; c < body.size(); c++)
      if (!seen_circle(u, centre(body, c, p, f), centre(body, c, from, f0), body.r)) return {k, "unseen"};
  }
  return {-1, ""};
}

// rows_fail as {ok, index: the first pose failing (-1: none), why: "collides", "unseen" or ""},
// on `sdf` and `unseen`, the body's circles `circ` (n, 2) of radius `circ_r` needing `margin`.
py::dict rows_clear(const SdfArray &sdf, const SdfArray &unseen, double ox, double oy, double res,
                    Eigen::MatrixXd poses, Eigen::MatrixXd circ, double circ_r, double margin) {
  check_grids(sdf, unseen);
  if (poses.cols() != 3) throw std::runtime_error("poses must be (S, 3): x, y, heading");
  const Grid g{sdf.data(), static_cast<int>(sdf.shape(0)), static_cast<int>(sdf.shape(1)), res, ox, oy};
  const Grid u{unseen.data(), g.nx, g.ny, res, ox, oy};
  const auto [index, why] = rows_fail(g, u, make_body(circ, circ_r, margin), poses);
  py::dict out;
  out["ok"] = index < 0, out["index"] = index, out["why"] = why;
  return out;
}

// --- escape smoothing: the search's moves as one quintic in (x, y, heading), rest to rest ---

using Smooth = SplineTrajectory::QuinticSplineND<3>;
using SmoothOptimizer = SplineTrajectory::SplineOptimizer<Smooth>;

// The limits a smoothed escape keeps: body-frame speeds forward, backward and sideways (m/s), the
// acceleration in the plane (m/s^2), the heading rate (rad/s), the lateral speed the controller
// gives at no heading rate (m/s) and the tube (m) about the searched polyline.
struct SmoothLimits {
  double v_fwd, v_back, v_side, acc, w_max, lat_max, tube;

  // The lateral speed allowed at heading rate `w`: the controller scales it by 1 - |w| / w_max.
  double lateral(double w) const {
    return std::max(0.0, std::min(v_side, lat_max * (1.0 - std::abs(w) / w_max)));
  }
};

// A knot every SMOOTH_RUN_MOVES moves of a run of one move (smooth_span): a quintic piece from
// rest to rest peaks at 1.875 times its mean speed, so a run in one piece is slow on average;
// with a free knot per move the speed holds near its cap through the run.
constexpr int SMOOTH_RUN_MOVES = 1;
// The pieces' first durations: translations at SCAN_SPOT_SPEED (m/s), as the move chain drives
// them, turns at this fraction of w_max.
constexpr double SMOOTH_INIT_SPEED = 0.3, SMOOTH_INIT_YAW = 0.8;
// The cost: SMOOTH_W_PENALTY on each cubic hinge, against jerk energy and total duration (s).
// A weaker penalty leaves sideways speed at the yaw cap past what validation passes.
constexpr double SMOOTH_W_PENALTY = 1e6, SMOOTH_W_ENERGY = 1e-5, SMOOTH_W_TIME = 1.0;
constexpr int SMOOTH_STEPS = 8;   // integration intervals per piece: every 0.0125 m or 5.6 deg of a move
// L-BFGS stops at SMOOTH_MAX_ITER iterations, or when the cost fell by less than
// SMOOTH_STOP_RATE (relative) over the last 3. The cap trades solve time against about 1 % of
// the trajectory's duration: near the optimum it crawls along the hinges. Wherever it stops,
// validation (smooth_refusal) judges the samples.
constexpr int SMOOTH_MAX_ITER = 150;
constexpr double SMOOTH_STOP_RATE = 1e-7;
// What validation lets the samples miss the costs' limits by: clearance (m), tube (m), limits (x).
constexpr double SMOOTH_TOL_CLEAR = 0.01, SMOOTH_TOL_TUBE = 0.02, SMOOTH_TOL_LIMIT = 1.1;
// The clearance hinge starts this far (m) past r + margin: a hinge's optimum lies a little
// inside it, and the gate may hold the rows to the full margin.
constexpr double SMOOTH_CLEAR_PAD = 0.01;
// The seen hinge's weight ramps in (smoothstep) from this far (rad) inside NOT_FORWARD_RAD, and
// from half the still speed to it: the cost stays smooth where rows_fail's seen rule starts to
// apply, and its gradient shows the optimiser that slowing for a turn, or turning the motion
// toward the nose, lifts it.
constexpr double SMOOTH_SEEN_RAMP_RAD = 5.0 * M_PI / 180.0;

// The distance each circle of `body` at `start` (x, y, heading) is held off unseen cells on `u`
// where it moves not forward: SMOOTH_CLEAR_PAD past r, or what it has at the start when less --
// a circle starting nearer is held no nearer, not pushed out.
Eigen::VectorXd seen_need(const Grid &u, const Body &body, const Eigen::Vector3d &start) {
  const Eigen::Vector2d f(std::cos(start(2)), std::sin(start(2)));
  Eigen::VectorXd need(body.size());
  for (int k = 0; k < body.size(); k++)
    need(k) = std::min(body.r + SMOOTH_CLEAR_PAD, u.at(centre(body, k, start.head<2>(), f)));
  return need;
}

// The integrand: cubic hinges on each circle's clearance on the grid (r + margin +
// SMOOTH_CLEAR_PAD), the distance from the polyline `way` past the tube, and the limits. Where
// the body moves not forward (rows_fail: more than NOT_FORWARD_RAD off the nose, faster than
// `still` m/s), each circle keeps `need` (seen_need) off unseen cells on `unseen`. `piece_row`:
// the row of `way` each piece starts at, where the tube's search starts (empty: row 0).
struct SmoothCost {
  static constexpr int kDerivativeOrder = 2;
  const Grid *g;
  const Body *body;
  const Eigen::MatrixXd *way;
  SmoothLimits lim;
  const Grid *unseen;
  Eigen::VectorXd need;
  double still;
  std::vector<int> piece_row;

  // 3 t^2 - 2 t^3 of t clamped to [0, 1], its derivative into `dt`.
  static double smoothstep(double t, double &dt) {
    dt = 0.0;
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    dt = 6.0 * t * (1.0 - t);
    return t * t * (3.0 - 2.0 * t);
  }

  // The seen hinge's weight at velocity `vxy` with the nose `u` (left `l`): 1 where rows_fail
  // judges the step, 0 well inside forward or still; its derivatives into `dv` and `dh`.
  double seen_weight(const Eigen::Vector2d &vxy, const Eigen::Vector2d &u, const Eigen::Vector2d &l,
                     Eigen::Vector2d &dv, double &dh) const {
    dv.setZero(), dh = 0.0;
    const double speed = vxy.norm();
    if (speed <= 0.5 * still) return 0.0;
    const double cos_off = std::clamp(vxy.dot(u) / speed, -1.0, 1.0), off = std::acos(cos_off);
    double ds, da;
    const double w_speed = smoothstep(2.0 * speed / still - 1.0, ds);
    const double w_dir = smoothstep((off - NOT_FORWARD_RAD) / SMOOTH_SEEN_RAMP_RAD + 1.0, da);
    dv = w_dir * ds * 2.0 / still * vxy / speed;
    if (da > 0.0) {
      // d off = -d cos_off / sin(off); sin(off) > sin(40 deg) here.
      const double k = -w_speed * da / SMOOTH_SEEN_RAMP_RAD / std::sin(off) / speed;
      dv += k * (u - cos_off * vxy / speed);
      dh = k * vxy.dot(l);
    }
    return w_speed * w_dir;
  }

  // SMOOTH_W_PENALTY e^3 for e > 0, its derivative into `de`.
  static double hinge(double e, double &de) {
    if (e <= 0.0) return de = 0.0;
    de = 3.0 * SMOOTH_W_PENALTY * e * e;
    return SMOOTH_W_PENALTY * e * e * e;
  }

  double operator()(const SplineTrajectory::IntegralPointInfo &at, const SplineTrajectory::IntegralState<3> &s,
                    SplineTrajectory::IntegralGradient<3> &d) const {
    const Eigen::Vector2d xy = s.p.head<2>(), vxy = s.v.head<2>(), axy = s.a.head<2>();
    const double h = s.p(2), w = s.v(2);
    const Eigen::Vector2d u(std::cos(h), std::sin(h)), l(-u(1), u(0));
    double cost = 0.0, de, seen_cost = 0.0, dws_dh;
    Eigen::Vector2d dws_dv;
    const double ws = seen_weight(vxy, u, l, dws_dv, dws_dh);
    for (int k = 0; k < body->size(); k++) {
      const Eigen::Vector2d c = centre(*body, k, xy, u);
      const Eigen::Vector2d dc_dh = body->off(k, 0) * l - body->off(k, 1) * u;
      Eigen::Vector2d grad;
      const double dist = g->at(c, &grad);
      cost += hinge(body->r + body->margin + SMOOTH_CLEAR_PAD - dist, de);
      Eigen::Vector2d dc = -de * grad;
      if (ws > 0.0) {
        const double seen = unseen->at(c, &grad);
        seen_cost += hinge(need(k) - seen, de);
        dc -= ws * de * grad;
      }
      d.p.head<2>() += dc;
      d.p(2) += dc.dot(dc_dh);
    }
    cost += ws * seen_cost;
    d.v.head<2>() += seen_cost * dws_dv, d.p(2) += seen_cost * dws_dh;
    // Within the tube the hinge is nil: only a sample past it needs the nearest point.
    const size_t piece = static_cast<size_t>(at.segment_index);
    if (!near_route(*way, xy, lim.tube, piece < piece_row.size() ? piece_row[piece] : 0)) {
      Eigen::Vector2d near;
      const double off = to_route(*way, xy, &near);
      cost += hinge(off - lim.tube, de);
      if (de > 0.0) d.p.head<2>() += de * (xy - near) / off;
    }
    // Body-frame speeds; d fwd / d h = lat, d lat / d h = -fwd.
    const double fwd = vxy.dot(u), lat = vxy.dot(l);
    cost += hinge(fwd - lim.v_fwd, de);
    d.v.head<2>() += de * u, d.p(2) += de * lat;
    cost += hinge(-fwd - lim.v_back, de);
    d.v.head<2>() -= de * u, d.p(2) -= de * lat;
    const double sl = lat < 0.0 ? -1.0 : 1.0, sw = w < 0.0 ? -1.0 : 1.0, cap = lim.lateral(w);
    cost += hinge(std::abs(lat) - cap, de);
    d.v.head<2>() += de * sl * l, d.p(2) -= de * sl * fwd;
    if (cap > 0.0 && cap < lim.v_side) d.v(2) += de * lim.lat_max / lim.w_max * sw;
    cost += hinge(std::abs(w) - lim.w_max, de);
    d.v(2) += de * sw;
    const double an = axy.norm();
    cost += hinge(an - lim.acc, de);
    if (de > 0.0) d.a.head<2>() += de * axy / an;
    return cost;
  }
};

struct SmoothObjective {
  SmoothCost integral;
};

using SmoothPoly = SmoothOptimizer::Polynomial;
using SmoothState = SmoothPoly::Derivatives<2>;

// Why the samples `rows` (S, 3), with their `states` (x, y, heading and their first two rates),
// may not be driven: "tube", "limits", "clearance" or "unseen"; "" when they may.
const char *smooth_refusal(const std::vector<SmoothState> &states, const Eigen::MatrixXd &rows,
                           const Grid &g, const Grid &u, const Body &body, const Eigen::MatrixXd &way,
                           const SmoothLimits &lim, double dt) {
  // A millimetre a row sideways is no sidestep (rows_fail's STILL_M).
  const double still = STILL_M / dt;
  for (size_t k = 0; k < states.size(); k++) {
    const auto &s = states[k];
    // Written as !(x <= limit): a NaN refuses.
    if (!(to_route(way, rows.row(k).head<2>().transpose()) <= lim.tube + SMOOTH_TOL_TUBE)) return "tube";
    const Eigen::Vector2d f(std::cos(s[0](2)), std::sin(s[0](2)));
    const double fwd = s[1].head<2>().dot(f), lat = s[1](1) * f(0) - s[1](0) * f(1), w = s[1](2);
    if (!(fwd <= SMOOTH_TOL_LIMIT * lim.v_fwd) || !(-fwd <= SMOOTH_TOL_LIMIT * lim.v_back) ||
        !(std::abs(lat) <= SMOOTH_TOL_LIMIT * lim.lateral(w) + still) ||
        !(std::abs(w) <= SMOOTH_TOL_LIMIT * lim.w_max) || !(s[2].head<2>().norm() <= SMOOTH_TOL_LIMIT * lim.acc))
      return "limits";
  }
  const Body loose{body.off, body.r, body.margin - SMOOTH_TOL_CLEAR};
  const auto [index, why] = rows_fail(g, u, loose, rows);
  if (index < 0) return "";
  return std::string(why) == "collides" ? "clearance" : "unseen";
}

struct SmoothSolve {
  SmoothOptimizer &opt;
  SmoothObjective &obj;
  Eigen::VectorXd x, grad;
  Clock::time_point t0;
  double budget_ms;
  int evals = 0;
  bool over = false;

  static double cost(void *self, const double *x, double *g, const int n) {
    auto *s = static_cast<SmoothSolve *>(self);
    s->x = Eigen::Map<const Eigen::VectorXd>(x, n);
    const auto r = s->opt.evaluate(s->x, s->grad, s->obj);
    s->evals++;
    Eigen::Map<Eigen::VectorXd>(g, n) = s->grad;
    return r.cost;
  }

  static int progress(void *self, const double *, const double *, const double, const double, const double,
                      const double, int, int, int) {
    auto *s = static_cast<SmoothSolve *>(self);
    s->over = s->budget_ms > 0.0 &&
              std::chrono::duration<double, std::milli>(Clock::now() - s->t0).count() > s->budget_ms;
    return s->over;
  }
};

// The quintic from rest at `way` row a to rest at row b (the unwrapped search poses), through
// moves a .. b - 1, into `poly`: "", or "solver" / "budget" (past `budget_ms` from `t0`; 0: none).
// Knots where the move changes, and every SMOOTH_RUN_MOVES moves of a run; the interior knots and
// the durations are optimised. The tube is about rows a .. b, the seen need from row a.
const char *smooth_span(const Grid &g, const Grid &u, const Body &body, const Eigen::MatrixXd &way, int a, int b,
                        const std::vector<std::string> &moves, const SmoothLimits &lim, double dt,
                        Clock::time_point t0, double budget_ms, int &evals, SmoothPoly &poly) {
  const Eigen::MatrixXd span = way.middleRows(a, b - a + 1);
  SplineTrajectory::SplineInput<3> in;
  std::vector<int> knots{a};
  for (int k = a; k < b; k++)
    if (k + 1 == b || moves[k] != moves[k + 1] || k + 1 - knots.back() == SMOOTH_RUN_MOVES) knots.push_back(k + 1);
  in.waypoints.resize(knots.size(), 3);
  for (size_t i = 0; i < knots.size(); i++) in.waypoints.row(i) = way.row(knots[i]);
  for (size_t i = 1; i < knots.size(); i++) {
    double len = 0.0;
    for (int k = knots[i - 1]; k < knots[i]; k++) len += (way.row(k + 1).head<2>() - way.row(k).head<2>()).norm();
    const double turn = std::abs(way(knots[i], 2) - way(knots[i - 1], 2));
    in.durations.push_back(len / SMOOTH_INIT_SPEED + turn / (SMOOTH_INIT_YAW * lim.w_max));
  }
  SplineTrajectory::OptimizerOptions opts;
  opts.energy_weight = SMOOTH_W_ENERGY;
  opts.duration_weight = SMOOTH_W_TIME;
  opts.integration_steps = SMOOTH_STEPS;
  std::vector<int> piece_row(knots.begin(), knots.end() - 1);
  for (int &k : piece_row) k -= a;
  SmoothObjective obj{SmoothCost{&g, &body, &span, lim, &u, seen_need(u, body, span.row(0).transpose()), STILL_M / dt,
                                 piece_row}};
  SmoothOptimizer opt;
  if (!opt.prepare(in, opts, obj)) return "solver";
  SmoothSolve solve{opt, obj, opt.initialGuess(), Eigen::VectorXd(), t0, budget_ms};
  lbfgs::lbfgs_parameter_t prm;
  lbfgs::lbfgs_load_default_parameters(&prm);
  prm.mem_size = 16;
  prm.max_iterations = SMOOTH_MAX_ITER;
  prm.g_epsilon = 1e-8;
  prm.past = 3;
  prm.delta = SMOOTH_STOP_RATE;
  Eigen::VectorXd x = solve.x;
  double fx;
  const int r = lbfgs::lbfgs_optimize(static_cast<int>(x.size()), x.data(), &fx, SmoothSolve::cost, nullptr,
                                      SmoothSolve::progress, &solve, &prm);
  evals += solve.evals;
  if (solve.over) return "budget";
  // A stalled line search leaves the last point it accepted: the samples' checks judge it.
  if ((r < 0 && r != lbfgs::LBFGSERR_MAXIMUMITERATION && r != lbfgs::LBFGSERR_MAXIMUMLINESEARCH &&
       r != lbfgs::LBFGSERR_MINIMUMSTEP) || !std::isfinite(fx) || !opt.update(x))
    return "solver";
  poly = opt.polynomial();
  return "";
}

// The escape's `poses` (M, 3: x, y, heading at each move's end, the first where the body stands)
// and `moves` (M - 1 labels) as quintics in (x, y, heading) from rest to rest (smooth_span),
// sampled every `dt` s: {ok, why, rung, poses (S, 3; none on "solver" or "budget"), duration (s),
// ms, iters (cost evaluations, both rungs)}. The first rung, "blend", is one quintic over all the
// moves. When it is refused and `budget_ms` (0: none) is not spent, the second, "rest", stops
// where a translation meets a turn or a turn a translation -- the seen rule refuses a backing
// blended into a turn that swings a circle toward unseen cells -- and blends only the runs between;
// `rung` is the last tried, and `why` its. The heading is unwrapped: it starts at poses[0]'s and
// ends at poses[-1]'s plus a multiple of 2 pi. Not ok, `why`: "solver" (no trajectory), "budget",
// or the samples' refusal -- "tube" (off the searched polyline by more than `tube` +
// SMOOTH_TOL_TUBE), "limits" (past SmoothLimits by more than SMOOTH_TOL_LIMIT), "clearance" or
// "unseen" (rows_fail with `margin` less SMOOTH_TOL_CLEAR).
py::dict escape_smooth(const SdfArray &sdf, const SdfArray &unseen, double ox, double oy, double res,
                       Eigen::MatrixXd poses, std::vector<std::string> moves, Eigen::MatrixXd circ, double circ_r,
                       double margin, double v_fwd, double v_back, double v_side, double acc, double w_max,
                       double lat_max, double tube, double dt, double budget_ms) {
  const auto t0 = Clock::now();
  check_grids(sdf, unseen);
  if (poses.cols() != 3 || poses.rows() < 2 || static_cast<int>(moves.size()) != poses.rows() - 1)
    throw std::runtime_error("poses must be (M, 3), M >= 2, with M - 1 moves");
  const Grid g{sdf.data(), static_cast<int>(sdf.shape(0)), static_cast<int>(sdf.shape(1)), res, ox, oy};
  const Grid u{unseen.data(), g.nx, g.ny, res, ox, oy};
  const Body body = make_body(circ, circ_r, margin);
  const SmoothLimits lim{v_fwd, v_back, v_side, acc, w_max, lat_max, tube};
  Eigen::MatrixXd way = poses;
  for (int k = 1; k < way.rows(); k++) way(k, 2) = way(k - 1, 2) + wrap_angle(poses(k, 2) - poses(k - 1, 2));
  const int m = static_cast<int>(moves.size());
  std::vector<int> rests{0};
  for (int k = 1; k < m; k++)
    if ((moves[k].rfind("turn", 0) == 0) != (moves[k - 1].rfind("turn", 0) == 0)) rests.push_back(k);
  rests.push_back(m);
  int evals = 0;
  Eigen::MatrixXd rows(0, 3);
  double duration = 0.0;
  // One rung: rest to rest between the `cuts` (way rows), the rows sampled across them.
  auto rung = [&](const std::vector<int> &cuts) -> const char * {
    std::vector<SmoothPoly> polys(cuts.size() - 1);
    for (size_t i = 0; i + 1 < cuts.size(); i++) {
      const char *why = smooth_span(g, u, body, way, cuts[i], cuts[i + 1], moves, lim, dt, t0, budget_ms, evals,
                                    polys[i]);
      if (*why) return rows.resize(0, 3), duration = 0.0, why;
    }
    duration = 0.0;
    for (const auto &p : polys) duration += p.duration();
    if (!std::isfinite(duration)) return rows.resize(0, 3), duration = 0.0, "solver";
    const int n = static_cast<int>(std::ceil(duration / dt - 1e-9)) + 1;
    std::vector<SmoothState> states(n);
    rows.resize(n, 3);
    size_t i = 0;
    double from = 0.0;     // the time polys[i] starts at
    for (int k = 0; k < n; k++) {
      const double t = std::min(k * dt, duration);
      while (i + 1 < polys.size() && t > from + polys[i].duration()) from += polys[i++].duration();
      states[k] = polys[i].evaluateDerivatives<2>(polys[i].startTime() + std::min(t - from, polys[i].duration()));
      rows.row(k) = states[k][0].transpose();
    }
    return smooth_refusal(states, rows, g, u, body, way, lim, dt);
  };
  const char *why = rung({0, m}), *name = "blend";
  const bool spent = budget_ms > 0.0 && std::chrono::duration<double, std::milli>(Clock::now() - t0).count() > budget_ms;
  if (*why && std::string(why) != "budget" && rests.size() > 2 && !spent) why = rung(rests), name = "rest";
  py::dict out;
  out["ok"] = std::string(why).empty(), out["why"] = why, out["rung"] = name, out["poses"] = rows;
  out["duration"] = duration, out["iters"] = evals;
  out["ms"] = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return out;
}

// (cost, gradient (3, 3): rows d/dp, d/dv, d/da) of escape_smooth's integrand alone at the
// state p, v, a (x, y, heading and their rates), about the polyline `way` (M, 3) from its first
// pose, rows every `dt` s: for tests.
py::tuple smooth_cost(const SdfArray &sdf, const SdfArray &unseen, double ox, double oy, double res,
                      Eigen::MatrixXd way, Eigen::MatrixXd circ, double circ_r, double margin, double v_fwd,
                      double v_back, double v_side, double acc, double w_max, double lat_max, double tube, double dt,
                      Eigen::Vector3d p, Eigen::Vector3d v, Eigen::Vector3d a) {
  check_grids(sdf, unseen);
  const Grid g{sdf.data(), static_cast<int>(sdf.shape(0)), static_cast<int>(sdf.shape(1)), res, ox, oy};
  const Grid u{unseen.data(), g.nx, g.ny, res, ox, oy};
  const Body body = make_body(circ, circ_r, margin);
  const SmoothCost c{&g, &body, &way, {v_fwd, v_back, v_side, acc, w_max, lat_max, tube}, &u,
                     seen_need(u, body, way.row(0).transpose()), STILL_M / dt};
  SplineTrajectory::IntegralState<3> s;
  s.p = p, s.v = v, s.a = a;
  SplineTrajectory::IntegralGradient<3> d;
  const double cost = c(SplineTrajectory::IntegralPointInfo{}, s, d);
  Eigen::Matrix3d grad;
  grad << d.p.transpose(), d.v.transpose(), d.a.transpose();
  return py::make_tuple(cost, grad);
}

// (cost, gradient (N, 2)) of the body term alone at control points `ctrl` (N, 2): for tests.
py::tuple body_cost(const SdfArray &sdf, double ox, double oy, double res, Eigen::MatrixXd ctrl,
                    Eigen::MatrixXd circ, double circ_r, double margin, py::dict params) {
  const Grid g{sdf.data(), static_cast<int>(sdf.shape(0)), static_cast<int>(sdf.shape(1)), res, ox, oy};
  const Body body = make_body(circ, circ_r, margin);
  Params pp{};
  pp.lambda_body = params["lambda_body"].cast<double>();
  pp.body_clear = params["body_clear"].cast<double>();
  Optimizer opt(g, body, pp);
  opt.P = ctrl.transpose();
  Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(2, opt.size());
  double cost;
  opt.body_cost(cost, grad);
  return py::make_tuple(cost, Eigen::MatrixXd(grad.transpose()));
}

// (cost, gradient (N, 2)) of the movers' term alone at control points `ctrl` (N, 2), knot
// interval ts: for tests.
py::tuple dyn_cost(Eigen::MatrixXd ctrl, double ts, Eigen::MatrixXd circ, double circ_r, py::dict params,
                   Eigen::VectorXd mover_times, py::array_t<double, py::array::c_style | py::array::forcecast> mover_centres,
                   Eigen::MatrixXd mover_radii) {
  const float zero = 0.0f;
  const Grid g{&zero, 1, 1, 1.0, 0.0, 0.0};
  const Body body = make_body(circ, circ_r, 0.0);
  Params pp{};
  pp.lambda_dyn = params["lambda_dyn"].cast<double>();
  pp.dyn_margin = params["dyn_margin"].cast<double>();
  Optimizer opt(g, body, pp);
  opt.P = ctrl.transpose();
  opt.ts = ts;
  const auto mc = mover_centres.unchecked<3>();
  opt.movers.times.assign(mover_times.data(), mover_times.data() + mover_times.size());
  for (py::ssize_t k = 0; k < mc.shape(0); k++) {
    std::vector<Eigen::Vector2d> cs;
    std::vector<double> rs;
    for (py::ssize_t j = 0; j < mc.shape(1); j++) cs.emplace_back(mc(k, j, 0), mc(k, j, 1)), rs.push_back(mover_radii(k, j));
    opt.movers.centre.push_back(cs);
    opt.movers.radius.push_back(rs);
  }
  Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(2, opt.size());
  double cost;
  opt.dyn_cost(cost, grad);
  return py::make_tuple(cost, Eigen::MatrixXd(grad.transpose()));
}

// Positions, velocities and accelerations (S, 2) of the spline `ctrl` (N, 2) with knot
// interval `ts` at `times` (S,), each clamped to its span.
py::tuple evaluate(Eigen::MatrixXd ctrl, double ts, Eigen::VectorXd times) {
  const Bspline sp{ctrl.transpose(), ts};
  Eigen::MatrixXd p(times.size(), 2), v(times.size(), 2), a(times.size(), 2);
  for (int k = 0; k < times.size(); k++) {
    p.row(k) = sp.eval(times(k), 0).transpose();
    v.row(k) = sp.eval(times(k), 1).transpose();
    a.row(k) = sp.eval(times(k), 2).transpose();
  }
  return py::make_tuple(p, v, a);
}

}  // namespace

PYBIND11_MODULE(tinynav_scan_bind, m) {
  m.doc() = "SCAN-Planner's B-spline local trajectory, in the plane";
  m.def("plan", &plan, py::arg("sdf"), py::arg("ox"), py::arg("oy"), py::arg("res"), py::arg("start_p"),
        py::arg("start_v"), py::arg("start_a"), py::arg("target_p"), py::arg("target_v"), py::arg("circ"),
        py::arg("circ_r"), py::arg("margin"), py::arg("params"), py::arg("random_init") = false,
        py::arg("failures") = 0, py::arg("seed") = 0u, py::arg("budget_ms") = 0.0, py::arg("debug") = false,
        py::arg("init_way") = Eigen::MatrixXd(0, 2), py::arg("mover_times") = Eigen::VectorXd(0),
        py::arg("mover_centres") = py::array_t<double>(std::vector<py::ssize_t>{0, 0, 2}),
        py::arg("mover_radii") = Eigen::MatrixXd(0, 0));
  m.def("reach", &reach, py::arg("sdf"), py::arg("ox"), py::arg("oy"), py::arg("res"), py::arg("start"),
        py::arg("target"), py::arg("circ"), py::arg("circ_r"), py::arg("margin"), py::arg("max_expand"),
        py::arg("start_yaw") = std::numeric_limits<double>::quiet_NaN(),
        py::arg("goal_yaw") = std::numeric_limits<double>::quiet_NaN());
  m.def("escape", &escape, py::arg("sdf"), py::arg("unseen"), py::arg("ox"), py::arg("oy"), py::arg("res"),
        py::arg("start"), py::arg("target"), py::arg("route"), py::arg("circ"), py::arg("circ_r"),
        py::arg("margin"), py::arg("radius"), py::arg("sidestep"), py::arg("max_expand"), py::arg("goal_checks"),
        py::arg("goal_expand"), py::arg("budget_ms") = 0.0);
  m.def("rows_clear", &rows_clear, py::arg("sdf"), py::arg("unseen"), py::arg("ox"), py::arg("oy"), py::arg("res"),
        py::arg("poses"), py::arg("circ"), py::arg("circ_r"), py::arg("margin"));
  m.def("escape_smooth", &escape_smooth, py::arg("sdf"), py::arg("unseen"), py::arg("ox"), py::arg("oy"),
        py::arg("res"), py::arg("poses"), py::arg("moves"), py::arg("circ"), py::arg("circ_r"), py::arg("margin"),
        py::arg("v_fwd"), py::arg("v_back"), py::arg("v_side"), py::arg("acc"), py::arg("w_max"), py::arg("lat_max"),
        py::arg("tube"), py::arg("dt"), py::arg("budget_ms") = 0.0);
  m.def("smooth_cost", &smooth_cost, py::arg("sdf"), py::arg("unseen"), py::arg("ox"), py::arg("oy"), py::arg("res"),
        py::arg("way"), py::arg("circ"), py::arg("circ_r"), py::arg("margin"), py::arg("v_fwd"), py::arg("v_back"),
        py::arg("v_side"), py::arg("acc"), py::arg("w_max"), py::arg("lat_max"), py::arg("tube"), py::arg("dt"),
        py::arg("p"), py::arg("v"), py::arg("a"));
  m.def("evaluate", &evaluate, py::arg("ctrl"), py::arg("ts"), py::arg("times"));
  m.def("dyn_cost", &dyn_cost, py::arg("ctrl"), py::arg("ts"), py::arg("circ"), py::arg("circ_r"), py::arg("params"),
        py::arg("mover_times"), py::arg("mover_centres"), py::arg("mover_radii"));
  m.def("body_cost", &body_cost, py::arg("sdf"), py::arg("ox"), py::arg("oy"), py::arg("res"), py::arg("ctrl"),
        py::arg("circ"), py::arg("circ_r"), py::arg("margin"), py::arg("params"));
}
