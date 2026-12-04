"""cmd_vel_control.py's node in C++ (cpp/cmd_vel_control): this execs the binary with
the values it reads from robot_specs, so the robot's config has one source.

Build it once per checkout, in the image:
    source /opt/ros/humble/setup.bash
    cd cpp/cmd_vel_control && colcon build
"""
import os
import sys

from tinynav.core.robot_specs import ROBOT_CONFIG
from tinynav.platforms.cmd_vel_control import YAW_BIAS_PATH

BINARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'cpp', 'cmd_vel_control',
                      'install', 'cmd_vel_control', 'lib', 'cmd_vel_control', 'cmd_vel_control')


def argv(robot=ROBOT_CONFIG, yaw_bias_path=YAW_BIAS_PATH):
    return [BINARY,
            '--max_linear_acc', repr(robot.max_linear_acc),
            '--max_linear_vel', repr(robot.max_linear_vel),
            '--max_angular_vel', repr(robot.max_angular_vel),
            '--min_linear_vel', repr(robot.min_linear_vel),
            '--min_angular_vel', repr(robot.min_angular_vel),
            '--min_spin_vel', repr(robot.min_spin_vel),
            '--yaw_bias_path', yaw_bias_path]


if __name__ == '__main__':
    args = argv()
    sys.stdout.flush()
    # argv[0] the launcher, so a process list still names the node by its script.
    os.execv(args[0], [os.path.abspath(__file__)] + args[1:] + sys.argv[1:])
