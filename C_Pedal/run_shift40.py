"""Free-base MuJoCo dynamics for two A/B cycles. All distances in SI."""
from shift40 import state,shape,test
from cpedal40 import load_model, fit, set_pose, mj, np, CubicSpline
from pathlib import Path
import json
OUT=Path(__file__).parent/'results'
DT=.001

def point(s,p,u):
    j=np.clip(np.searchsorted(s,u)-1,0,len(s)-2)
    return p[j]+(u-s[j])/(s[j+1]-s[j])*(p[j+1]-p[j])

def crossing(s,p,x):
    # First centerline crossing of the original plane from the head.
    if p[0,0]<x-1e-8:
        return np.nan,np.nan
    ids=np.flatnonzero((p[:-1,0]>=x-1e-8)&(p[1:,0]<x))
    if not len(ids):return np.nan,np.nan
    j=ids[0]
    u=s[j]+(s[j+1]-s[j])*(x-p[j,0])/(p[j+1,0]-p[j,0])
    return u,j


def correct(s,d,origin,lt,offset,gain,reg):
    # Moving the head-side chain about each downstream hinge.
    p=d.xanchor[1:]
    world=d.xaxis[1:]
    J=[]; b=[]
    for u,w in [(lt,1.),(max(0,lt-.105),.55),(lt+.055,.32)]:
        x=point(s,p,u)
        goal=origin+[lt-u,0,0]
        weights=(s>u)*np.clip(1-(s-lt)/1.15,0,1)
        jac=np.cross(x-p,world).T*weights
        J.append(jac*w)
        b.append((goal-x)*w)
    J=np.vstack(J)
    err=np.concatenate(b)
    step=J.T@np.linalg.solve(J@J.T+reg**2*np.eye(9),err)
    return np.clip(offset*(1-gain*.025)+gain*step,-.45,.45)


def run(kp=120,kd=1.2,ta=3.,tb=5.,mode='ringservo',view=False,gain=.006,reg=.25):

    if not (OUT/"shift.csv").exists() or (OUT/"shift.csv").stat().st_mtime < Path(__file__).with_name("shift40.py").stat().st_mtime: test()
    offset=np.zeros(40)
    a=np.loadtxt(OUT/'shift.csv',delimiter=',',skiprows=1)
    spl=[CubicSpline(v[:,2],v[:,6:46]) for v in np.split(a,4)]
    m,s=load_model()
    assert abs(m.opt.timestep-DT)<1e-10
    m.geom_condim[:]=3
    m.actuator_gainprm[:,0]=kp
    m.actuator_biasprm[:,1:3]=[-kp,-kd]
    d=mj.MjData(m)
    rot,q0=fit(m,d,s)
    p=set_pose(m,d,rot,spl[0](0))
    d.qpos[2]+=.046-p[:,2].min()
    d.ctrl[:]=spl[0](0)
    mj.mj_step(m,d,nstep=1500)
    mj.mj_forward(m,d)
    origin=d.xanchor[1].copy()
    if 'ring' in mode:
        from hoop_scene import ring_model
        m=ring_model(origin)
        m.geom_condim[:]=3
        m.actuator_gainprm[:,0]=kp
        m.actuator_biasprm[:,1:3]=[-kp,-kd]
        e=mj.MjData(m)
        e.qpos[:]=d.qpos
        e.qvel[:]=d.qvel
        e.time=d.time
        e.ctrl[:]=d.ctrl
        d=e
        mj.mj_forward(m,d)
        print('initial',min([c.dist for c in d.contact]+[0]))
    print('origin',origin,flush=True)
    import time
    viewer=None
    if view:
        from mujoco.viewer import launch_passive
        viewer=launch_passive(m,d,show_left_ui=False,show_right_ui=False)
        viewer.cam.lookat[:]=origin+[-.63,0,-.04]
        viewer.cam.distance=2.55
        viewer.cam.azimuth=75
        viewer.cam.elevation=-20
        viewer.opt.sitegroup[:]=0
    clock=time.monotonic()
    snaps={"start":d.qpos.copy()}
    rim=np.array([m.geom(i).name.startswith("rim") for i in range(m.ngeom)])
    depth=0.; contacts=0
    rows=[]; poses=[];peak=0
    for idx,f in enumerate(spl):
        k,ph=idx//2,'AB'[idx%2]
        n=round((ta if ph=='A' else tb)/DT)
        for i in range(n+1):
            t=i/n
            u=t*t*(3-2*t)
            target=f(u)
            lt=state(k,ph,u)[0]
            if i%20==0 or i==n:
                mj.mj_kinematics(m,d)
                p=d.xanchor[1:]
                err=point(s,p,lt)-origin
                feed,j=crossing(s,p,origin[0])
                radial=np.linalg.norm((point(s,p,feed)-origin)[1:]) if np.isfinite(feed) else np.nan
                rows.append([d.time-1.5,k,idx%2,u,lt,feed,radial,*(p[0]-origin),*err,np.mean((target-d.qpos[7:])**2)])
                poses.append(d.qpos.copy())
            if i==n:
                snaps[f"{k+1}{ph}"]=d.qpos.copy()
                break
            if "servo" in mode and i%5==0:
                mj.mj_kinematics(m,d)
                offset=correct(s,d,origin,lt,offset,gain,reg)
            d.ctrl[:]=np.clip(target+offset,-1.55,1.55)
            mj.mj_step(m,d)
            if "ring" in mode and d.ncon:
                hit=rim[d.contact.geom].any(axis=1)
                if hit.any():
                    contacts+=1
                    depth=max(depth,float(-d.contact.dist[hit].min()))
            if viewer is not None and i%16==0:
                if not viewer.is_running():return
                viewer.sync()
                time.sleep(max(0,clock+d.time-1.5-time.monotonic()))
            peak=max(peak,np.max(abs(d.actuator_force)))
        print(f"Cycle {k+1} - {ph}: plan={lt*1000:.2f} mm, feed={feed*1000:.2f} mm, radial={radial*1000:.2f} mm",flush=True)
    a=np.array(rows)
    assert np.isfinite(a[:,7:]).all() and abs(d.time-1.5-2*(ta+tb))<1e-6
    ends=a[a[:,3]==1]
    results=dict(mode=mode,origin_m=origin.tolist(),kp=kp,kd=kd,ta=ta,tb=tb,
        phase_end_feed_mm=(1000*ends[:,5]).tolist(),
        target_mm=1000*a[-1,4],actual_mm=1000*a[-1,5],
        head_dx_mm=1000*a[-1,7],max_radial_mm=1000*np.nanmax(a[:,6]),
        missing_crossings=int(np.isnan(a[:,6]).sum()),peak_Nm=float(peak),
        max_rim_depth_mm=1000*depth,rim_contact_steps=contacts,
        nominal_joint_rms_deg=np.degrees(np.sqrt(a[:,-1].mean())))
    print(json.dumps(results,indent=2),flush=True)

    folder=OUT/('ab_'+mode)
    folder.mkdir(exist_ok=True,parents=True)
    np.savetxt(folder/'trace.csv',a,delimiter=',',comments='',
        header='t,cycle,is_B,q,target_m,feed_m,radial_m,head_dx,head_dy,head_dz,err_x,err_y,err_z,nominal_mse_rad2')
    np.savez_compressed(folder/'states.npz',time=a[:,0],qpos=poses,origin=origin)
    (folder/'metrics.json').write_text(json.dumps(results,indent=2))
    if viewer is not None: viewer.close()
    if 'ring' in mode:
        from shift_frames import frames
        frames(m,snaps,origin,folder)
    return results

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['base','servo','ring','ringservo'],default='ringservo')
    parser.add_argument('--headless',action='store_true')
    args=parser.parse_args()
    run(mode=args.mode,view=not args.headless)
