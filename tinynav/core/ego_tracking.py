"""Short route tracking and terminal speed selection for EGO."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from tinynav.core.ego_safety import command_clearance, footprint_clearance

def short_route_replay(center,yaw,velocity,occupied,origin,res,route,edge):
    from tinynav.core.ego_safety import footprint_clearance, rollout
    from tinynav.core.ego_safety import brake_sweep
    esdf=distance_transform_edt(~occupied)*res
    idx=int(np.linalg.norm(route-center[:2],axis=1).argmin())
    station=np.r_[0.,np.linalg.norm(np.diff(route,axis=0),axis=1).cumsum()]
    local=route[max(0,idx-4):idx+28]
    def quality(path,w):
        end=path[-1,:2]
        nearest=int(np.linalg.norm(local-end,axis=1).argmin())+max(0,idx-4)
        progress=station[nearest]-station[idx]
        lateral=np.linalg.norm(end-route[nearest])
        tangent=route[min(nearest+4,len(route)-1)]-route[nearest]
        heading=np.arctan2(tangent[1],tangent[0])
        error=abs(np.angle(np.exp(1j*(heading-path[-1,2]))))
        return 2.6*progress-1.1*lateral-.65*error-.15*abs(w)
    best=None
    for v in (.12,.16,.22,.28):
        if v<velocity[0]-.11 or v>max(.12,velocity[0]+.11):
            continue
        for w in np.linspace(-.75,.75,13):
            cmd=(v,float(w))
            pose=np.r_[center[:2],yaw]
            # Roll the existing command and candidate through the same guard used online.
            guard=command_clearance(pose,cmd,velocity,esdf,origin,res,edge)
            if guard<.10:
                continue
            path=rollout(center[:2],yaw,*cmd,steps=10)
            planned=np.vstack((path,brake_sweep(path[-1],cmd)))
            clr=float(footprint_clearance(planned,esdf,origin,res,edge=edge).min())
            if clr<.10:
                continue
            value=quality(path,w)+.32*min(.5,clr)
            if best is None or value>best[0]:
                best = (value, cmd, path)
    if best is None:
        return (0.,0.),np.repeat(center[None,:2],2,axis=0)
    _, cmd, path = best
    return cmd,path[:,:2]


def auto_short_route(node,center,yaw,velocity,occupied,origin,res,route,edge,command,points,fine):
    if route is None or len(route)<5 or node.target_pose is None:
        node.auto_short=False
        return command,points
    station=np.r_[0.,np.linalg.norm(np.diff(route,axis=0),axis=1).cumsum()]
    idx=int(np.linalg.norm(route-center[:2],axis=1).argmin())
    s0=station[idx]
    remaining=station[-1]-s0
    if remaining<.65 or fine:
        node.auto_short=False
        return command,points
    samples=np.clip(s0+np.array([-.18,.25,.65,1.35,1.95]),station[0],station[-1])
    xy=np.column_stack([np.interp(samples,station,route[:,j]) for j in range(2)])
    headings=np.arctan2(np.diff(xy[:,1]),np.diff(xy[:,0]))
    swing=float(np.max(abs(np.angle(np.exp(1j*(headings[1:]-headings[0]))))))
    aligned=abs(np.angle(np.exp(1j*(headings[0]-yaw))))<.44
    arc=np.r_[0.,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
    bad=arc[-1]<.22 or abs(command[1])>.52 and command[0]<.18
    near_route=np.linalg.norm(route[idx]-center[:2])<.38
    esdf=distance_transform_edt(~occupied)*res
    ij=np.floor((xy-origin)/res).astype(int)
    valid=((ij>=0)&(ij<occupied.shape)).all(axis=1)
    corridor=bool(valid.all() and esdf[tuple(ij.T)].min()<.65)
    active=getattr(node,'auto_short',False)
    old_s=getattr(node,'auto_s',s0)
    if active and (s0-old_s>=1.55 and swing<.28 and aligned and not bad):
        node.auto_short=False
        return command,points
    trigger=near_route and corridor and (swing>.72 and aligned or swing>.32 and bad)
    if not active and not trigger:
        return command,points
    short,local=short_route_replay(center,yaw,velocity,occupied,origin,res,route,edge)
    if not active:
        if short[0]==0. and velocity[0]<.30:
            return command,points
        node.auto_short=True
        node.auto_s=s0
        node.ego.reset_side()
    return short,local


def terminal_brake(node,pose,velocity,route,occ,origin,res,command):
    from tinynav.core.ego_safety import LINEAR_ACC, MIN_CLEARANCE
    if route is None or len(route)<2 or node.target_pose is None:
        return command
    goal=route[-1]
    if np.linalg.norm(goal-node.target_pose[:2])>.05:
        return command
    delta=goal-pose[:2]
    remaining=float(np.linalg.norm(delta))
    if remaining>1.10 or remaining<=.20 or command[0]<0.:
        return command

    # Track towards the real endpoint at low speed when this is supported
    # by the live grid; the original controller checks the applied command again.
    heading=float(np.angle(np.exp(1j*(np.arctan2(delta[1],delta[0])-pose[2]))))
    longitudinal=max(0.,float(delta@np.array([np.cos(pose[2]),np.sin(pose[2])])))
    lease=1./12.
    room=max(0.,longitudinal-.13)
    cap=max(0.,np.sqrt((LINEAR_ACC*lease)**2+2*LINEAR_ACC*room)-LINEAR_ACC*lease)
    base=(min(command[0],cap),command[1])
    if abs(heading)>.75 or longitudinal<.02:
        return base
    approach=(min(.28,cap,max(.10,.85*remaining))*max(.45,np.cos(heading)),
              float(np.clip(1.7*heading,-.65,.65)))
    esdf=distance_transform_edt(~occ)*res
    result=approach if command_clearance(pose,approach,velocity,esdf,origin,res,node.ego_edge)>=MIN_CLEARANCE else base
    return result


def measure_spline(spline,center,yaw,path,esdf,origin,res,edge):
    if len(spline)<3:
        return dict(points=len(spline))
    d=np.r_[0.,np.linalg.norm(np.diff(spline,axis=0),axis=1).cumsum()]
    if d[-1]<.02:
        return dict(points=len(spline))
    queries=np.unique(np.r_[np.linspace(0,d[-1],max(4,int(d[-1]/.04)+1)),min(.46,d[-1]),min(.50,d[-1])])
    xy=np.column_stack([np.interp(queries,d,spline[:,j]) for j in range(2)])
    delta=np.diff(xy,axis=0)
    heading=np.arctan2(delta[:,1],delta[:,0])
    swept=np.column_stack((xy,np.r_[heading,heading[-1]]))
    clearance=footprint_clearance(swept,esdf,origin[:2],res,edge=edge)
    end=xy[np.searchsorted(queries,min(.50,d[-1]))]
    aim=xy[np.searchsorted(queries,min(.46,d[-1]))]-center
    motion=float(np.angle(np.exp(1j*(np.arctan2(aim[1],aim[0])-yaw))))
    progress=np.r_[0.,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
    i=int(np.linalg.norm(path-center,axis=1).argmin())
    j=int(np.linalg.norm(path-end,axis=1).argmin())
    return dict(points=len(spline),length=float(d[-1]),turn_deg=float(np.degrees(motion)),advance_m=float(progress[j]-progress[i]),
                close_05_m=float(clearance[queries<=min(.50,d[-1])].min()),full_m=float(clearance.min()))
