"""Shared geometric checks for EGO at the point of cmd_vel publication."""
import math
import numpy as np

FRONT = .30
REAR = .30
HALF_WIDTH = .15
MIN_CLEARANCE = .10
MAX_FORWARD = .55
MAX_TURN = .75
LINEAR_ACC = .60


def edge_points(step=.05):
    fl, rl, hw = FRONT, REAR, HALF_WIDTH
    f = np.linspace(-rl, fl, int(np.ceil((fl + rl) / step)) + 1)
    s = np.linspace(-hw, hw, int(np.ceil(2 * hw / step)) + 1)
    return np.concatenate([np.stack([f, np.full_like(f, hw)], 1), np.stack([f, np.full_like(f, -hw)], 1),
                           np.stack([np.full_like(s, fl), s], 1), np.stack([np.full_like(s, -rl), s], 1)])

EDGE = edge_points()

def rollout(center, yaw, v, w, steps=20, dt=.1):
    """Unicycle poses [steps + 1, 3] (x, y, yaw) for a constant command."""
    out = [(center[0], center[1], yaw)]
    for _ in range(steps):
        x, y, th = out[-1]
        th = th + w * dt
        out.append((x + v * dt * np.cos(th), y + v * dt * np.sin(th), th))
    return np.array(out)

def footprint_clearance(poses, esdf, origin, res, *, edge=EDGE):
    """Per pose, the smallest distance from the footprint outline to an obstacle cell's surface (m).
    The ESDF holds center-to-center distances, so half a cell is subtracted; bilinear interpolation
    avoids the up-to-half-cell error of reading the 10cm grid at cell centers."""
    c, sn = np.cos(poses[:, 2:3]), np.sin(poses[:, 2:3])
    gx = (poses[:, :1] + c * edge[:, 0] - sn * edge[:, 1] - origin[0]) / res - 0.5
    gy = (poses[:, 1:2] + sn * edge[:, 0] + c * edge[:, 1] - origin[1]) / res - 0.5
    x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
    fx, fy = gx - x0, gy - y0
    def at(i, j):
        ok = (i >= 0) & (i < esdf.shape[0]) & (j >= 0) & (j < esdf.shape[1])
        return np.where(ok, esdf[np.clip(i, 0, esdf.shape[0] - 1), np.clip(j, 0, esdf.shape[1] - 1)], 0.)
    d = ((1 - fx) * (1 - fy) * at(x0, y0) + fx * (1 - fy) * at(x0 + 1, y0)
         + (1 - fx) * fy * at(x0, y0 + 1) + fx * fy * at(x0 + 1, y0 + 1))
    return np.nan_to_num(d, nan=0.).min(axis=1) - res / 2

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

    travel=rollout(pose[:2],pose[2],*velocity,steps=10)
    swept=np.vstack((travel,brake_sweep(pose,velocity),brake_sweep(pose,previous)))
    return float(footprint_clearance(swept,esdf,origin,resolution,edge=edge).min())


def terminal_approach(pose, goal, previous, occupied, origin, resolution, edge):
    """Try a short alignment and straight approach when the local spline fails."""
    from scipy.ndimage import distance_transform_edt

    delta = goal - pose[:2]
    distance = float(np.linalg.norm(delta))
    if not .20 < distance <= 1.25 or not occupied.any():
        return None
    esdf = distance_transform_edt(~occupied)*resolution
    bearing = math.atan2(delta[1], delta[0])
    error = math.remainder(bearing-pose[2], 2*math.pi)
    if abs(error) > .12:
        command = (0., math.copysign(min(.48,max(.25,1.7*abs(error))),error))
    else:
        command = (min(.20,max(.10,(distance-.20)*1.4)), 0.)
    if not command_clearance(pose,command,previous,esdf,origin,resolution,edge)>=MIN_CLEARANCE:
        return None

    # Check the whole short finish as well as the next controller sweep.
    yaw = pose[2]+np.linspace(0.,error,max(3,int(abs(error)/.035)+1))
    turn = np.column_stack((np.repeat(pose[None,:2],len(yaw),axis=0),yaw))
    stop = goal - delta*(.18/distance)
    xy = np.linspace(pose[:2],stop,max(3,int(distance/.025)+1))
    straight = np.column_stack((xy,np.full(len(xy),bearing)))
    if not footprint_clearance(np.vstack((turn,straight)),esdf,origin,resolution,edge=edge).min()>=MIN_CLEARANCE:
        return None
    return command,xy
