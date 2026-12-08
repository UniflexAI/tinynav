"""Adapter to the pinned EGO Planner 2D worker."""
import os
from pathlib import Path
import select
import subprocess
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt


class EgoLocalPlanner:
    def __init__(self):
        binary = os.environ.get("TINYNAV_EGO_BINARY", str(Path(__file__).resolve().parents[2] / "build/ego_bridge"))
        if not os.access(binary, os.X_OK):
            raise RuntimeError(f"EGO bridge missing or not executable at {binary}; run scripts/build_ego_bridge.sh")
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
        self.side_extension = None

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
        from tinynav.core.ego_safety import edge_points, footprint_clearance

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
        release = .95 if self.side_extension is None else self.side_extension[1]+.32
        if current>release:
            self.reset_side()
            return self.solve(center,yaw,speed,ref,obs)

        esdf = distance_transform_edt(~occupied)*resolution
        edge = edge_points()
        obstacle_station,obstacle_lateral=(obs-anchor)@forward,(obs-anchor)@left
        # The short template rejoins at 1.22 m. Look for a separate occupied
        # region beyond the first box that could obstruct that return.
        ahead=(obstacle_station>.95)&(obstacle_station<2.65)&(abs(obstacle_lateral)<.72)
        def checked_spline(spline):
            if len(spline)<3:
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
            return dist

        def ordinary_route():
            # Bypass templates can fail in corners where the regular route is clear.
            spline=self.solve(center,yaw,speed,ref,obs)
            if checked_spline(spline) is None:
                return np.empty((0,2))
            self.reset_side()
            return spline

        def candidate(side, extension=None):
            lane = (left_edge+.38) if side>0 else (right_edge-.38)
            approach = max(current+.15,-.48)
            if side*lateral_now>side*lane-.10:
                approach = current+.12
            way = np.array([center,anchor+approach*forward+lane*left,
                            anchor+max(approach+.15,.68)*forward+lane*left])
            merge_after=1.22
            if extension is not None:
                lane_shift,far=extension
                outer=side*max(abs(lane)+lane_shift,.74)
                first_station=max(current+.20,-.52)
                second_station=max(first_station+.20,.22)
                nodes=[center]
                # Stay on the chosen side through both occupied regions,
                # then return past their far end.
                if current < far:
                    entry_lateral=side*max(side*lateral_now, min(abs(outer),.74))
                    nodes.append(anchor+first_station*forward+entry_lateral*left)
                    if second_station<far:
                        nodes.append(anchor+second_station*forward+outer*left)
                    nodes.append(anchor+max(current+.22,far)*forward+outer*left)
                else:
                    nodes.append(anchor+(current+.18)*forward+lateral_now*left)
                way=np.asarray(nodes)
                merge_after=max(far+.66,current+.46)
            merge_station = (route-anchor)@forward
            merge = np.flatnonzero(merge_station>merge_after)
            way = np.vstack((way,route[merge[0]:] if len(merge) else goal[None]))
            length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(way,axis=0),axis=1))]
            horizon=min(length[-1],4.2 if extension is None else 5.5)
            samples=np.linspace(0.,horizon,max(5,int(np.ceil(horizon/.24))+1))
            guide = np.column_stack([np.interp(samples,length,way[:,i]) for i in range(2)])
            heading=np.array([np.cos(yaw),np.sin(yaw)])
            probe=min(.46,horizon)
            near_guide=np.array([np.interp(probe,samples,guide[:,j]) for j in range(2)])
            if (near_guide-center)@heading < -.10:
                return None
            spline = self.solve(center,yaw,speed,guide,obs)
            if len(spline)<3:
                return None
            station = (spline-anchor)@forward
            span = (station>=-.08)&(station<=.52)
            if current<.52 and (not span.any() or np.min(side*((spline[span]-anchor)@left))<.23):
                return None
            if station.max()<min(.72,float((goal-anchor)@forward)-.1):
                return None
            dist=checked_spline(spline)
            if dist is None:
                return None
            if dist[-1]>1.50*horizon+.30:
                return None
            # Check the detour in route station coordinates, where a fast loop can
            # otherwise look like a valid side choice solely because it clears OCC.
            route_station=np.r_[0.,np.linalg.norm(np.diff(route,axis=0),axis=1).cumsum()]
            sample_s=np.linspace(0.,dist[-1],max(3,int(dist[-1]/.05)+1))
            sampled=np.column_stack([np.interp(sample_s,dist,spline[:,j]) for j in range(2)])
            near=np.linalg.norm(sampled[:,None,:]-route[None,:,:],axis=2).argmin(axis=1)
            backward=float(-np.minimum(np.diff(route_station[near]),0.).sum())
            if backward>.55:
                return None
            idx = min(np.searchsorted(dist,.46),len(spline)-1)
            aim = spline[idx]-center
            error = abs(np.arctan2(np.sin(np.arctan2(aim[1],aim[0])-yaw),np.cos(np.arctan2(aim[1],aim[0])-yaw)))
            return dist[-1]+.8*error, spline

        def choose(side, committed=None):
            result=candidate(side,committed)
            if result is not None:
                return result,committed
            if not ahead.any():
                return None
            far=float(obstacle_station[ahead].max())+.38
            if committed is not None:
                far=max(far,committed[1])
            for shift in (.12,.30,.48):
                extension=(shift,far)
                if extension==committed:
                    continue
                result=candidate(side,extension)
                if result is not None:
                    return result,extension
            return None

        if self.side:
            selected=choose(self.side,self.side_extension)
            if selected is not None:
                result,self.side_extension=selected
                self.failed_same_side=0
                return result[1]
            self.failed_same_side+=1
            if self.failed_same_side>=4:
                selected=choose(-self.side)
                if selected is not None:
                    result,self.side_extension=selected
                    self.side=-self.side
                    self.failed_same_side=0
                    return result[1]
            return ordinary_route()

        feasible=[(result[0],side,result[1],extension) for side in (-1,1)
                  if (selection:=choose(side)) is not None for result,extension in (selection,)]
        if feasible:
            _,self.side,spline,self.side_extension=min(feasible,key=lambda item:item[0])
            return spline
        return ordinary_route()
