"""Fit opposing occupied edges in the direction of the requested route."""
import numpy as np

def detect(occupied, origin, res, pose, goal):
    cloud = origin[:2] + (np.argwhere(occupied)+.5)*res
    forward = np.asarray(goal)-pose[:2]
    if np.linalg.norm(forward)<.8:
        return None
    forward /= np.linalg.norm(forward)
    left = np.array([-forward[1],forward[0]])
    relative = cloud-pose[:2]
    station, lateral = relative@forward,relative@left
    use=(station>.75)&(station<3.1)&(abs(lateral)<1.55)
    cloud=cloud[use]
    if len(cloud)<12:
        return None

    best=None
    for angle in np.linspace(-.30,.30,25):
        n=np.cos(angle)*forward+np.sin(angle)*left
        t=np.array([-n[1],n[0]])
        u,v=(cloud-pose[:2])@n,(cloud-pose[:2])@t
        for s in np.arange(.80,3.1,.05):
            row=v[abs(u-s)<.085]
            if len(row)<12:
                continue
            row=np.sort(row)
            gaps=np.diff(row)
            for j in np.flatnonzero((gaps>=.50)&(gaps<=.90)):
                if j<4 or len(row)-j<6 or abs((row[j]+row[j+1])/2)>.48:
                    continue
                if np.ptp(row[:j+1])<.25 or np.ptp(row[j+1:])<.25:
                    continue
                score=min(j+1,len(row)-j-1) + .25*len(row) - 4*abs(angle) - .1*s
                if best is None or score>best[0]:
                    best=(score,pose[:2]+s*n+(row[j]+row[j+1])/2*t,n,gaps[j])
    if best is None:
        return None
    _, center, normal, width = best
    tangent=np.array([-normal[1],normal[0]])
    local=cloud-center
    station,lateral=local@normal,local@tangent
    # Use the front surface on both sides. Selecting the first return per
    # lateral bin keeps the far wall edge from pulling the heading around.
    samples=[]
    for v in np.arange(-1.30,1.31,.11):
        if abs(v)<.43:
            continue
        strip=(abs(lateral-v)<.06)&(abs(station)<.25)
        if strip.any():
            idx=np.flatnonzero(strip)[np.argmin(station[strip])]
            samples.append([lateral[idx],station[idx]])
    if len(samples)<8:
        return None
    samples=np.asarray(samples)
    if np.count_nonzero(samples[:,0]<0)<3 or np.count_nonzero(samples[:,0]>0)<3:
        return None
    slope,offset=np.polyfit(samples[:,0],samples[:,1],1)
    residual=samples[:,1]-slope*samples[:,0]-offset
    keep=abs(residual-np.median(residual))<.065
    if np.count_nonzero(keep)>=6 and np.ptp(samples[keep,0])>1.:
        slope,offset=np.polyfit(samples[keep,0],samples[keep,1],1)
    if abs(slope)>.35:
        return None
    normal_new=normal-slope*tangent
    normal_new/=np.linalg.norm(normal_new)
    tangent_new=np.array([-normal_new[1],normal_new[0]])
    center=center+offset*normal
    along,across=(cloud-center)@normal_new,(cloud-center)@tangent_new
    boundary=abs(along)<.10
    l=across[boundary&(across<-.16)]
    r=across[boundary&(across>.16)]
    if not len(l) or not len(r):
        return None
    width=float(r.min()-l.max())
    if not .50<=width<=.90:
        return None
    center=center+(r.min()+l.max())*.5*tangent_new
    return center,normal_new,width

def refine(observation, esdf, origin, res, edge):
    """Choose a centerline by checking the oriented chassis through the opening."""
    from tinynav.core.ego_safety import footprint_clearance

    center, forward, width = observation
    heading=np.arctan2(forward[1],forward[0])
    left=np.array([-forward[1],forward[0]])
    offsets, corrections=np.meshgrid(np.linspace(-.035,.035,15),np.linspace(-.025,.025,11))
    headings=heading+corrections.ravel()
    tangent=np.column_stack((np.cos(headings),np.sin(headings)))
    centers=center+offsets.ravel()[:,None]*left
    points=centers[:,None,:]+np.linspace(-.36,.95,48)[None,:,None]*tangent[:,None,:]
    poses=np.concatenate((points,np.broadcast_to(headings[:,None,None],(*points.shape[:2],1))),axis=2)
    score=footprint_clearance(poses.reshape(-1,3),esdf,origin,res,edge=edge).reshape(points.shape[:2]).min(axis=1)
    shortfall=np.where(score>=.10,0.,1.)
    index=int(np.argmax(np.minimum(score,.135)-shortfall-.32*abs(corrections.ravel())-.32*abs(offsets.ravel())))
    if score[index]<.10:
        return None
    return centers[index],tangent[index],width


class DoorAlignment:
    """Use a 5 cm rolling volume only for confirmed narrow passage candidates."""

    resolution = .05
    shape = (140, 140, 80)

    def __init__(self):
        self.reset()

    def reset(self):
        self.grid = None
        self.origin = -np.asarray(self.shape) * self.resolution / 2
        self.observed = None
        self.door = None
        self.stable = 0
        self.frame = 0
        self.done = False
        self.last_candidate = -1
        self.bypassing = False

    def step(self, pose, goal, route, side, coarse, origin, depth, transform,
             intrinsics, ray_step, config, edge):
        from dataclasses import replace
        from scipy.ndimage import distance_transform_edt
        from tinynav.core.planning_node import build_obstacle_map, update_rolling_occupancy_grid

        self.frame += 1
        if self.done:
            return None
        scan = self.frame % 4 == 1
        route_offset = np.linalg.norm(route-pose[:2],axis=1).min() if route is not None and len(route) else 0.
        if not side:
            self.bypassing = False
        elif route_offset > .18:
            self.bypassing = True
        if self.grid is None and scan:
            if not self.bypassing and route_offset <= .18:
                candidate = detect(coarse, origin, .10, pose, goal)
                if candidate is not None and candidate[2] <= .735:
                    self.grid = np.zeros(self.shape)
                    self.last_candidate = self.frame

        if self.grid is None:
            return None
        res = self.resolution
        self.grid,self.origin = update_rolling_occupancy_grid(
            self.grid,self.origin,depth,transform,intrinsics,res,ray_step)
        fine = build_obstacle_map(self.grid,self.origin,res,transform[2,3],replace(config,dilation_cells=0))
        if scan and (self.door is None or (pose[:2]-self.door[0])@self.door[1] < -.78):
            observed = detect(fine,self.origin,res,pose,goal)
            if observed is not None and observed[2] <= .725:
                aligned = (self.observed is not None
                           and np.linalg.norm(observed[0]-self.observed[0]) < .24
                           and observed[1]@self.observed[1] > .985)
                self.stable = self.stable+1 if aligned else 1
                self.observed = observed
                self.last_candidate = self.frame
                if self.stable >= 2:
                    fitted = refine(observed,distance_transform_edt(~fine)*res,self.origin,res,edge)
                    if fitted is not None:
                        self.door = fitted
            else:
                self.observed = None
                self.stable = 0
        if self.door is None:
            if self.frame-self.last_candidate > 24:
                self.grid = None
                self.origin = -np.asarray(self.shape)*res/2
                self.observed = None
                self.stable = 0
            return None

        center,forward,_ = self.door
        signed = float((pose[:2]-center)@forward)
        if signed > .95:
            self.done = True
            self.grid = None
            return None
        left = np.array([-forward[1],forward[0]])
        error = float((pose[:2]-center)@left)
        close = signed > -.78
        max_angle = .08 if close else .34
        desired = np.arctan2(forward[1],forward[0])-np.clip(np.arctan2(error,.62),-max_angle,max_angle)
        heading_error = np.arctan2(np.sin(desired-pose[2]),np.cos(desired-pose[2]))
        speed = 0. if abs(heading_error)>(.13 if close else .28) else (.20 if close else .32)
        yaw_rate = float(np.clip(2.6*heading_error,-.38,.38))
        # Publish the commanded approach followed by the centerline segment.
        points = np.vstack((pose[:2],center+max(signed+.12,-.60)*forward,center+.95*forward))
        return (speed,yaw_rate),points,fine,self.origin[:2]
