"""Offline replay of the actual timer body, without ROS or /cmd_vel output."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from tinynav.platforms.arc_allocator import ArcAllocator


def twist(v=0.0, w=0.0):
    return NS(linear=NS(x=v, y=0.0), angular=NS(z=w))


def timer():
    source = Path('tinynav/platforms/cmd_vel_control.py').read_text()
    tree = ast.parse(source)
    node = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == 'CmdVelControlNode')
    node.body = [fn for fn in node.body if fn.name in ('cmd_timer_callback', '_clamp_step')]
    node.bases = []
    env = dict(np=np, Twist=twist, time=NS(monotonic=lambda: 10.0))
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'timer', 'exec'), env)
    return env[node.name]


Timer = timer()


def run(enabled, rate, speed=1.0, age=0.1, pause=False, active=True):
    out = []
    node = Timer()
    vars(node).update(use_arc_mpc=enabled, arc_mpc=ArcAllocator(), _paused=pause,
                      _nav_active=active, last_path_update_time=10-age, path_stale_slow_s=0.35,
                      path_stale_stop_s=0.8, path_period_ema=0.12, path_stale_slow_factor=3.5,
                      path_stale_stop_factor=5, latest_cmd=twist(speed, rate), prev_cmd=twist(),
                      cmd_pub=NS(publish=out.append), max_linear_acc=0.6, max_angular_speed=0.75,
                      min_effective_linear_speed=0.2, min_effective_angular_speed=0.3)
    for _ in range(120):
        node.last_cmd_pub_time = 10 - 1/12
        node.cmd_timer_callback()
    return [(cmd.linear.x, cmd.angular.z) for cmd in out]


if __name__ == '__main__':
    for k in range(1, 8):
        rate = k * 0.75 / 7
        base, test = (run(flag, rate) for flag in (False, True))
        assert [v for v,w in base] == [v for v,w in test]
        assert all(w == 0 or 0.3 <= w <= 0.75 for v,w in test)
        assert run(True, -rate) == [(v, -w) for v,w in test]
        def peak(trace):
            return max(abs(np.cumsum([w - rate * v for v,w in trace]))) / 12
        print(f'{rate:.6f} rad/s | peak error {peak(base):.6f} -> {peak(test):.6f} rad')
        assert peak(test) < peak(base)
    for case in [dict(speed=-0.3), dict(speed=0), dict(age=0.5), dict(age=1),
                 dict(pause=True), dict(active=False)]:
        for rate in (0.18, 0.64):
            assert run(False, rate, **case) == run(True, rate, **case)
    print('12 bypass cases matched')
