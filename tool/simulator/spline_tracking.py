"""Time-parameterized local path tracking for the simulator."""
import math
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.ndimage import distance_transform_edt


class SplineTracker:
    accel = .60
    decel = .80
    angular_limit = .75
    speed_limit = .55

    def __init__(self):
        self.source = None
        self.points = None
        self.times = None
        self.v = 0.
        self.degree = None

    def prepare(self, route, clear):
        route = np.asarray(route)
        if self.source is not None and np.array_equal(route, self.source):
            return
        self.source = route.copy()
        segment = np.linalg.norm(np.diff(route, axis=0), axis=1)
        route = route[np.r_[True, segment > .001]]
        self.points = None
        if len(route) < 2:
            return
        length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
        count = max(9, int(length/.025)+1)
        # Preserve A* corners as controls; if cubic cuts into OCC, use the polyline.
        for degree in (min(3, len(route)-1), 1):
            tck, _ = splprep(route.T, s=0, k=degree)
            u = np.linspace(0,1,count)
            points = np.array(splev(u,tck)).T
            if clear(points):
                break
        else:
            return
        self.points, self.degree = points, degree
        ds = np.maximum(np.linalg.norm(np.diff(points, axis=0), axis=1), 1e-5)
        tangent = np.unwrap(np.arctan2(np.diff(points[:,1]),np.diff(points[:,0])))
        curvature = np.abs(np.diff(tangent,prepend=tangent[0]))/ds
        speed = np.r_[np.minimum(self.speed_limit, .58/np.maximum(curvature,.1)),0.]
        speed[0] = min(speed[0],self.v)
        for i,d in enumerate(ds):
            speed[i+1] = min(speed[i+1],math.sqrt(speed[i]**2+2*self.accel*d))
        for i in reversed(range(len(ds))):
            speed[i] = min(speed[i],math.sqrt(speed[i+1]**2+2*self.decel*ds[i]))
        dt = 2*ds/np.maximum(speed[:-1]+speed[1:],.03)
        self.times = np.r_[0,np.cumsum(dt)]
        self.speed = speed

    def command(self, pos, yaw, dt):
        if self.points is None:
            self.v = 0.
            return 0.,0.
        idx = int(np.argmin(np.linalg.norm(self.points-pos,axis=1)))
        target = self.points[min(idx+10,len(self.points)-1)]
        delta = target-pos
        if np.linalg.norm(self.points[-1]-pos)<.14:
            self.v = 0.
            return 0.,0.
        angle = (math.atan2(delta[1],delta[0])-yaw+math.pi)%(2*math.pi)-math.pi
        # Sample the time-parameterized reference slightly ahead to start from rest.
        speed = np.interp(self.times[idx]+.18,self.times,self.speed)
        desired = speed*max(0.,math.cos(angle)) if abs(angle)<.75 else 0.
        self.v = float(np.clip(desired,max(0.,self.v-self.decel*dt),self.v+self.accel*dt))
        return self.v,float(np.clip(2.3*angle,-self.angular_limit,self.angular_limit))


def occupancy_clear(mask):
    resolution = mask["resolution"]
    origin = np.array(mask["origin"])
    shape = np.array([mask["height"],mask["width"]])
    blocked = np.asarray(mask["data"]).reshape(shape)>0
    clearance = distance_transform_edt(~blocked)*resolution if blocked.any() else np.full(shape,np.inf)
    def clear(points, margin=.19):
        cells = np.floor((points-origin)/resolution).astype(int)
        cells = cells[((cells>=0)&(cells<shape)).all(axis=1)]
        return bool(np.all(clearance[tuple(cells.T)]>margin))
    return clear
