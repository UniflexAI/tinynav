"""Spark-only adapter to the pinned EGO Planner 2D worker."""
import os
import select
import subprocess
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt


class EgoLocalPlanner:
    def __init__(self):
        binary = os.environ["TINYNAV_EGO_BINARY"]
        self.process = subprocess.Popen(
            [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1,
        )
        self.last_ms = 0.0
        self.memory_enabled = os.environ.get("TINYNAV_EGO_SIDE_MEMORY", "1") == "1"
        self.reset_side()
        if self._line(2.0) != "READY":
            self.close()
            raise RuntimeError("EGO worker failed to initialize")

    def _line(self, timeout):
        if self.process is None or not select.select([self.process.stdout], [], [], timeout)[0]:
            return ""
        return self.process.stdout.readline().strip()

    def close(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
        self.process = None

    def plan(self, center, yaw, speed, goal, route, occupied, origin, resolution):
        if self.process is None:
            return np.empty((0,2))
        if np.linalg.norm(goal - center) <= .20:
            return np.repeat(center[None],2,axis=0)
        if route is not None and len(route):
            nearest=np.linalg.norm(route-center,axis=1).argmin()
            points=np.vstack((center,route[nearest+1:],goal))
        else:
            points=np.vstack((center,goal))
        points=points[np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>.025]]
        lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        horizon=min(3.8,lengths[-1])
        # The cubic optimizer fixes three control points at each end.
        # With K reference samples it has K + 2 control points and needs K > 4.
        sample_count = max(5, int(np.ceil(horizon / .33)) + 1)
        distance = np.linspace(0., horizon, sample_count)
        ref=np.column_stack([np.interp(distance,lengths,points[:,i]) for i in range(2)])
        obs=origin[:2]+(np.argwhere(occupied)+.5)*resolution
        if self.memory_enabled and route is not None and len(route)>1:
            return self.plan_with_side(center,yaw,speed,goal,route,ref,obs,occupied,origin,resolution)
        return self.solve(center,yaw,speed,ref,obs)

    def reset_side(self):
        self.anchor = None
        self.side = 0
        self.failed_same_side = 0

    def solve(self, center, yaw, speed, ref, obs):
        if self.process is None:
            return np.empty((0,2))
        header=[*center,yaw,speed,len(ref),len(obs)]
        row=[*header,*ref.ravel(),*obs.ravel()]
        try:
            payload=" ".join(map(str,row))+"\n"
            self.process.stdin.write(payload)
            self.process.stdin.flush()
            raw=self._line(.45)
        except (BrokenPipeError,OSError):
            raw=""
        if not raw:
            print("EGO worker response missing; returncode", self.process.poll(),file=sys.stderr,flush=True)
            self.close()
            return np.empty((0,2))
        data=np.fromstring(raw,sep=" ")
        if data.size<2 or not np.isfinite(data).all() or data.size != 2+2*int(data[0]):
            return np.empty((0,2))
        self.last_ms=float(data[1])
        return data[2:].reshape(-1,2)


    def plan_with_side(self, center, yaw, speed, goal, route, ref, obs, occupied, origin, resolution):
        from tinynav.rl.rl_planner import _edge_points, footprint_clearance
        from tinynav.rl.ppo_planner import PPOGeometry

        if self.anchor is None:
            nearest = np.linalg.norm(route-center,axis=1).argmin()
            downstream = route[min(nearest+8,len(route)-1)]
            forward = downstream-route[nearest]
            if np.linalg.norm(forward)<.2:
                return self.solve(center,yaw,speed,ref,obs)
            forward /= np.linalg.norm(forward)
            left = np.array([-forward[1], forward[0]])
            base = route[nearest]
            station, lateral = (obs-base)@forward, (obs-base)@left
            blocking = (station>.30)&(station<2.7)&(abs(lateral)<.31)
            if not blocking.any():
                return self.solve(center,yaw,speed,ref,obs)
            near = float(station[blocking].min())
            cluster = (station>=near-.11)&(station<=near+.7)&(abs(lateral)<.67)
            self.anchor = (base+near*forward,forward,left,
                           min(-.32,float(lateral[cluster].min())),
                           max(.32,float(lateral[cluster].max())))

        anchor, forward, left, right_edge, left_edge = self.anchor
        current = float((center-anchor)@forward)
        lateral_now = float((center-anchor)@left)
        if current>.95:
            self.reset_side()
            return self.solve(center,yaw,speed,ref,obs)

        esdf = distance_transform_edt(~occupied)*resolution
        edge = _edge_points(footprint=PPOGeometry(front=.30,rear=.30,half_width=.15))
        def candidate(side):
            lane = (left_edge+.38) if side>0 else (right_edge-.38)
            approach = max(current+.15,-.48)
            if side*lateral_now>side*lane-.10:
                approach = current+.12
            way = np.array([center,anchor+approach*forward+lane*left,
                            anchor+max(approach+.15,.68)*forward+lane*left])
            merge_station = (route-anchor)@forward
            merge = np.flatnonzero(merge_station>1.22)
            way = np.vstack((way,route[merge[0]:] if len(merge) else goal[None]))
            length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(way,axis=0),axis=1))]
            samples = np.linspace(0.,min(length[-1],4.2),max(5,int(np.ceil(min(length[-1],4.2)/.24))+1))
            guide = np.column_stack([np.interp(samples,length,way[:,i]) for i in range(2)])
            spline = self.solve(center,yaw,speed,guide,obs)
            if len(spline)<3:
                return None
            station = (spline-anchor)@forward
            span = (station>=-.08)&(station<=.52)
            if current<.52 and (not span.any() or np.min(side*((spline[span]-anchor)@left))<.23):
                return None
            if station.max()<min(.72,float((goal-anchor)@forward)-.1):
                return None
            chord = np.linalg.norm(np.diff(spline,axis=0),axis=1)
            dist = np.r_[0.,chord.cumsum()]
            if dist[-1]<.15:
                return None
            dense = np.linspace(0.,dist[-1],int(np.ceil(dist[-1]/.045))+1)
            xy = np.column_stack([np.interp(dense,dist,spline[:,i]) for i in range(2)])
            delta=np.diff(xy,axis=0)
            heading=np.arctan2(delta[:,1],delta[:,0])
            poses = np.column_stack((xy,np.r_[heading,heading[-1]]))
            clearance = float(footprint_clearance(poses,esdf,origin,resolution,edge=edge).min())
            if clearance<.10:
                return None
            idx = min(np.searchsorted(dist,.46),len(spline)-1)
            aim = spline[idx]-center
            error = abs(np.arctan2(np.sin(np.arctan2(aim[1],aim[0])-yaw),np.cos(np.arctan2(aim[1],aim[0])-yaw)))
            return dist[-1]+.8*error, spline

        if self.side:
            result = candidate(self.side)
            if result is not None:
                self.failed_same_side = 0
                return result[1]
            self.failed_same_side += 1
            if self.failed_same_side>=4:
                alternate = candidate(-self.side)
                if alternate is not None:
                    self.side = -self.side
                    self.failed_same_side = 0
                    return alternate[1]
            return np.empty((0,2))

        feasible = [(result[0],side,result[1]) for side in (-1,1)
                    if (result := candidate(side)) is not None]
        if feasible:
            _, self.side, spline = min(feasible,key=lambda result: result[0])
            return spline
        return np.empty((0,2))
