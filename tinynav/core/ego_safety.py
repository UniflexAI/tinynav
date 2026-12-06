"""Shared geometric checks for Spark EGO at the point of cmd_vel publication."""
import math
import numpy as np

FRONT = .30
REAR = .30
HALF_WIDTH = .15
MIN_CLEARANCE = .10
MAX_FORWARD = .55
MAX_TURN = .75
LINEAR_ACC = .60


def edge_points():
    from tinynav.rl.ppo_planner import PPOGeometry
    from tinynav.rl.rl_planner import _edge_points

    return _edge_points(footprint=PPOGeometry(front=FRONT,rear=REAR,half_width=HALF_WIDTH))


def brake_sweep(pose, velocity):
    """One 12 Hz lease followed by bounded linear and angular deceleration."""
    x,y,heading=map(float,pose)
    linear,angular=map(float,velocity)
    points=[]
    for i in range(1,53):
        updated=heading+angular/48
        x+=linear*math.cos(.5*(updated+heading))/48
        y+=linear*math.sin(.5*(updated+heading))/48
        heading=updated
        points.append((x,y,heading))
        if i>=4:
            linear=math.copysign(max(0.,abs(linear)-LINEAR_ACC/48),linear)
            angular=math.copysign(max(0.,abs(angular)-1.5/48),angular)
        if not (linear or angular):
            break
    return points


def command_clearance(pose, velocity, previous, esdf, origin, resolution, edge):
    from tinynav.rl.rl_planner import footprint_clearance, rollout

    travel=rollout(pose[:2],pose[2],*velocity,steps=10)
    swept=np.vstack((travel,brake_sweep(pose,velocity),brake_sweep(pose,previous)))
    return float(footprint_clearance(swept,esdf,origin,resolution,edge=edge).min())
