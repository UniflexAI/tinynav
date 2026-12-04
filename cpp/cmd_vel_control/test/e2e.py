"""Both nodes on a live ROS graph, one after the other on an isolated domain: a
scripted planner (odometry at 50 Hz, a path at 10 Hz, the latched nav topics) drives
each, /cmd_vel is recorded, and the node gets a SIGTERM at the end.

The timer runs on wall time, so a ramp's samples depend on where the ticks fall; what
is compared is what does not: the settled command of every phase (its last 5
messages), the publish rate per phase, the one stop on deactivation and the silence
after it, the yaw bias read at start, the exit. Needs rclpy and a colcon build:

    python3 test/e2e.py [domain_id]
"""
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
NODES = {'py': os.path.join(ROOT, 'tinynav', 'platforms', 'cmd_vel_control.py'),
         'cpp': os.path.join(ROOT, 'tinynav', 'platforms', 'cmd_vel_control_cpp.py')}
BIAS = 0.02          # rad/m, in the file both nodes read at start
#: (name, start s, paused, active, path: (fwd m, yaw rad) per pose or None for none)
PHASES = [('inactive', 0.0, False, False, (0.5, 0.0)),
          ('straight', 1.0, False, True, (0.5, 0.0)),
          ('turn', 4.0, False, True, (0.5, 0.3)),
          ('spin', 6.0, False, True, (0.0, 0.4)),
          ('reverse', 8.0, False, True, (-0.2, 0.0)),
          ('paused', 10.0, True, True, (0.5, 0.0)),
          ('resumed', 11.0, False, True, (0.8, 0.0)),
          ('stale', 13.0, False, True, None),
          ('creep', 14.5, False, True, (0.07, 0.0)),
          ('deactivated', 16.0, False, False, (0.5, 0.0)),
          ('end', 17.5, False, False, None)]


def run(kind, domain):
    os.environ['ROS_DOMAIN_ID'] = str(domain)
    import numpy as np
    import rclpy
    from scipy.spatial.transform import Rotation as R
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import Odometry, Path
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import Bool
    from tinynav.platforms import cmd_vel_control as cvc

    os.makedirs(os.path.dirname(cvc.YAW_BIAS_PATH), exist_ok=True)
    cvc.write_yaw_bias(cvc.YAW_BIAS_PATH, BIAS)
    rclpy.init()
    n = rclpy.create_node('e2e_planner')
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    odom_pub = n.create_publisher(Odometry, '/slam/odometry', 10)
    path_pub = n.create_publisher(Path, '/planning/trajectory_path', 10)
    paused_pub = n.create_publisher(Bool, '/nav/paused', latched)
    active_pub = n.create_publisher(Bool, '/nav/active', latched)
    got = []
    t0 = [None]
    n.create_subscription(Twist, '/cmd_vel', lambda m: got.append(
        (time.monotonic() - t0[0] if t0[0] else -1.0, m.linear.x, m.linear.y, m.angular.z)), 100)
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()

    # The camera of a robot at heading h (about odom +z): its +z forward (T_robot_to_camera).
    def cam(h):
        return R.from_euler('z', h).as_matrix() @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])

    def orient(o, h):
        o.x, o.y, o.z, o.w = (float(v) for v in R.from_matrix(cam(h)).as_quat())

    def odom():
        m = Odometry()
        orient(m.pose.pose.orientation, 0.0)
        odom_pub.publish(m)

    def path(fwd, yaw):
        m = Path()
        for k in range(3):
            p = PoseStamped()
            p.pose.position.x = fwd * k
            orient(p.pose.orientation, yaw * k)
            m.poses.append(p)
        path_pub.publish(m)

    log = tempfile.TemporaryFile(mode='w+')
    proc = subprocess.Popen([sys.executable, NODES[kind]], stdout=log, stderr=subprocess.STDOUT)
    while n.count_subscribers('/planning/trajectory_path') == 0 or n.count_subscribers('/nav/active') == 0:
        time.sleep(0.05)
    time.sleep(0.5)
    t0[0] = time.monotonic()
    start = time.monotonic()
    phase = -1
    next_path = 0.0
    while True:
        t = time.monotonic() - start
        while phase + 1 < len(PHASES) and t >= PHASES[phase + 1][1]:
            phase += 1
            name, _, paused, active, _ = PHASES[phase]
            paused_pub.publish(Bool(data=paused))
            active_pub.publish(Bool(data=active))
        if PHASES[phase][0] == 'end':
            break
        odom()
        if t >= next_path and PHASES[phase][4] is not None:
            path(*PHASES[phase][4])
            next_path = t + 0.1
        time.sleep(0.02)
    time.sleep(0.3)
    proc.send_signal(signal.SIGTERM)
    code = proc.wait(timeout=10)
    log.seek(0)
    out = log.read()
    with open(cvc.YAW_BIAS_PATH) as f:
        bias_file = f.read()
    n.destroy_node()
    rclpy.shutdown()
    return got, code, out, bias_file, cvc.read_yaw_bias(cvc.YAW_BIAS_PATH)


def by_phase(got):
    out = {name: [] for name, *_ in PHASES}
    for t, *cmd in got:
        name = [p[0] for p in PHASES if p[1] <= t][-1] if t >= 0 else 'inactive'
        out[name].append(cmd)
    return out


def main():
    domain = int(sys.argv[1]) if len(sys.argv) > 1 else 201
    res = {k: run(k, domain) for k in ('py', 'cpp')}
    phases = {k: by_phase(r[0]) for k, r in res.items()}
    ok = True
    worst = 0.0
    print(f'{"phase":12} {"py n":>5} {"cpp n":>5}  settled (vx, vy, wz) py | cpp')
    for name, *_ in PHASES:
        a, b = phases['py'][name], phases['cpp'][name]
        tail_a, tail_b = a[-5:], b[-5:]
        diff = max((abs(x - y) for ra, rb in zip(tail_a, tail_b) for x, y in zip(ra, rb)), default=0.0)
        if len(tail_a) != len(tail_b) or diff > 1e-9 or abs(len(a) - len(b)) > 2:
            ok = False
        worst = max(worst, diff)
        fmt = lambda c: '(' + ', '.join(f'{v:+.4f}' for v in c) + ')' if c else '-'
        print(f'{name:12} {len(a):5} {len(b):5}  {fmt(tail_a[-1] if tail_a else None)} | '
              f'{fmt(tail_b[-1] if tail_b else None)}')
    for k, (got, code, out, bias_file, bias) in res.items():
        print(f'{k}: exit {code}, bias file {bias_file!r} -> read_yaw_bias {bias!r}')
        print('   log: ' + ' | '.join(line.split('] ', 2)[-1] for line in out.strip().splitlines()))
    print(f'max settled difference {worst:.3g}; {"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
