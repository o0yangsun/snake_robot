"""Takemori et al. TRO 2021, Table II and Eqs. 10-16. SI units."""
import argparse
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline

XML = Path(__file__).resolve().parents[1] / "Snake_Robot_Gait" / "mujoco_model" / "Snake_Robot_o40.xml"
import os
XML = Path(os.environ.get('SNAKE_ROBOT_MODEL_DIR', XML.parent)).expanduser().resolve() / XML.name
H,W,D = .100,.250,.400
A = np.hypot(H,W/2)
R = (4*A*A+D*D)/(16*A)
B = 2*np.arctan2(2*A,D)  # Derived from (11),(13). Printed (15) doubles beta.
L = 4*R*B
PERIOD = 2*L

def curve(s):
    """Head to tail along -X. Each unit dips to one of two support lines."""
    n,u = np.divmod(s,L)
    side = 1-2*(n%2)
    t = u/R
    theta = np.where(t<B,t,np.where(t<3*B,2*B-t,t-4*B))
    x = np.where(t<B,0,np.where(t<3*B,D/2,D))
    mid = (t>=B)&(t<3*B)
    x += np.where(mid,-1,1)*R*np.sin(theta)
    y = R*(1-np.cos(theta))
    y = np.where(mid,A-y,y)
    return np.column_stack((-(n*D+x),side*y*W/(2*A),H-y*H/A))

def integral(s):
    # Exact antiderivatives of the two projected curvatures.
    n,u = np.divmod(s,L)
    t = u/R
    angle = np.where(t<B,t,np.where(t<3*B,2*B-t,t-4*B))
    return np.array([-angle*H/A,-angle*(1-2*(n%2))*W/(2*A)])

def load_model():
    m=mj.MjModel.from_xml_path(str(XML))
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    assert m.nu==40 and m.nq==47 and np.array_equal(m.actuator_trnid[:,0],np.arange(1,41))
    assert np.allclose(d.xaxis[1:],np.tile([[0,1,0],[0,0,1]],(20,1)))
    spacing=np.linalg.norm(np.diff(d.xanchor[1:],axis=0),axis=1)
    assert np.allclose(spacing,np.resize([.0675,.0695],39))
    return m,np.r_[0,spacing.cumsum()]

def seed(s):
    # Voronoi cells of same-axis hinges, extended periodically at ends.
    h=(s[2]-s[0])/2
    return (integral(s+h)-integral(s-h))[np.arange(40)%2,np.arange(40)]

def set_pose(m,d,rot,q):
    d.qpos[3:7]=np.roll((rot*Rotation.from_quat(np.roll(m.qpos0[3:7],-1))).as_quat(),1)
    d.qpos[7:]=q
    mj.mj_kinematics(m,d)
    return d.xanchor[1:].copy()

def center(x):
    return x-x.mean(axis=0)

def fit(m,d,s):
    return fit_target(m,d,curve(s),seed(s))

def fit_target(m,d,points,q0):
    target=center(points)
    q=q0.copy()
    rot=Rotation.identity()
    # Damped least squares. Global rotation is only used to fit the free base.
    reg=.025
    for _ in range(16):
        p=center(set_pose(m,d,rot,q))
        diff=p[:,None,:]-p[None,:,:]
        J=np.cross(d.xaxis[None,1:],diff)*np.tri(40,k=-1)[:,:,None]
        G=np.cross(np.eye(3),p[:,None,:])
        J=center(np.concatenate((G,J),axis=1)).transpose(0,2,1).reshape(120,43)
        rhs=J.T@(target-p).ravel()+reg**2*np.r_[np.zeros(3),q0-q]
        step=np.linalg.solve(J.T@J+np.eye(43)*(reg**2+.002**2),rhs)
        step/=max(1,np.max(abs(step))/.45)
        rot=Rotation.from_rotvec(step[:3])*rot
        q=np.clip(q+step[3:],-1.56,1.56)
        if np.linalg.norm(step)<1e-6:
            break
    return rot,q

def build(m,s,N=240):
    data=mj.MjData(m)
    phases=np.arange(N)*PERIOD/N
    poses=[fit(m,data,s-u) for u in phases]
    q=np.array([v for _,v in poses])
    return poses[0][0],CubicSpline(np.r_[phases,PERIOD],np.vstack([q,q[0]]),bc_type='periodic')

def error(m,d,q,s):
    p=center(set_pose(m,d,Rotation.identity(),q))
    target=center(curve(s))
    rot,_=Rotation.align_vectors(target,p)
    return np.linalg.norm(rot.apply(p)-target,axis=1)*1000



def verify(m,s,f):
    assert np.isclose(2*R*(1-np.cos(B)),A) and np.isclose(4*R*np.sin(B),D)
    assert np.allclose(curve(np.array([0,L/2,L,1.5*L,2*L])),
                       [[0,0,H],[-D/2,W/2,0],[-D,0,H],[-1.5*D,-W/2,0],[-2*D,0,H]])
    d=mj.MjData(m)
    u=(np.arange(480)+.5)*PERIOD/480
    assert np.max(abs(f(u)))<np.pi/2 and np.allclose(f(0),f(PERIOD))
    stats={}
    for name,qs in [('uniform64', [seed(.064*np.arange(40)+x) for x in u]),
                    ('actual_spacing',[seed(s+x) for x in u]),('fit',f(-u))]:
        e=np.array([error(m,d,q,s+x) for x,q in zip(u,qs)])
        stats[name]=dict(rms_mm=float(np.sqrt(np.mean(e**2))),p95_mm=float(np.percentile(e,95)),
                         max_mm=float(e.max()))
    assert stats['fit']['rms_mm']<stats['actual_spacing']['rms_mm']
    return stats

def simulate(m,s,rot,f,cycles,speed,viewer=None,d=None,feedback=False):
    import time
    check_data=mj.MjData(m)
    if d is None:
        d=mj.MjData(m)
    p=set_pose(m,d,rot,f(0))
    d.qpos[2]+=.046-p[:,2].min()
    dt=m.opt.timestep
    warm=round(1/dt)
    steps=round(PERIOD*cycles/speed/dt)
    start=time.monotonic()
    samples=[]
    peak=0.
    for i in range(warm+steps+1):
        phase=(max(0,i-warm)*speed*dt)%PERIOD
        goal=f(-phase)
        if feedback:
            # Outer loop on the original XML position servos, with command saturation.
            vel=-speed*f(-phase,1) if i>=warm else 0.
            command=goal+5*(goal-d.qpos[7:])+.07*(vel-d.qvel[6:])
            d.ctrl[:]=np.clip(command,*m.actuator_ctrlrange.T)
        else:
            d.ctrl[:]=goal
        mj.mj_step(m,d)
        peak=max(peak,float(np.max(abs(d.actuator_force))))
        if i==warm:
            origin=d.subtree_com[0].copy()
        if i>=warm and ((i-warm)%20==0 or i==warm+steps):
            pos=d.subtree_com[0]-origin
            err=np.degrees(d.qpos[7:]-goal)
            shape=error(m,check_data,d.qpos[7:],s+phase)
            samples.append([d.time-1,*pos*1000,np.sqrt(np.mean(err**2)),np.sqrt(np.mean(shape**2)),d.ncon])
        if viewer is not None and i%10==0:
            if not viewer.is_running():
                return None
            if i >= warm:
                with viewer.lock():
                    viewer.cam.lookat[0]=d.subtree_com[0,0]
                if (i-warm)%2000==0:
                    print(f"t={(i-warm)*dt:.1f}s  x={pos[0]*1000:.1f} mm  y={pos[1]*1000:.1f} mm", flush=True)
            viewer.sync()
            time.sleep(max(0,start+d.time-time.monotonic()))
    a=np.array(samples)
    assert np.isfinite(a).all() and abs(d.time-(warm+steps+1)*dt)<1e-6
    return a,dict(delta_mm=a[-1,1:4].tolist(),peak_Nm=peak,
                  joint_rms_deg=float(np.sqrt(np.mean(a[:,4]**2))),
                  dynamic_shape_rms_mm=float(np.sqrt(np.mean(a[:,5]**2))))

def main(argv=None):
    import json
    parser=argparse.ArgumentParser(description="40-joint C-pedal ground test")
    parser.add_argument('--mode',choices=['xml','feedback','contact3','tuned'],default='xml')
    parser.add_argument('--view',action='store_true')
    parser.add_argument('--cycles',type=int,default=2)
    parser.add_argument('--speed',type=float,default=.09,help='phase speed in m/s')
    args=parser.parse_args(argv)
    if args.cycles<1 or not 0<args.speed<1:
        parser.error('cycles >= 1, 0 < speed < 1')
    m,s=load_model()
    if args.mode in ('contact3','tuned'):
        m.geom_condim[:]=3
    if args.mode=='tuned':
        m.actuator_gainprm[:,0]=120
        m.actuator_biasprm[:,1:3]=[-120,-1.2]
    rot,f=build(m,s)
    report=dict(mode=args.mode,cycles=args.cycles,speed=args.speed,geometry=verify(m,s,f))
    if args.view:
        from mujoco.viewer import launch_passive
        d=mj.MjData(m)
        with launch_passive(m,d) as viewer:
            viewer.cam.lookat[:]=[-.7,0,.1]
            viewer.cam.distance=3.0
            viewer.cam.azimuth=90
            viewer.cam.elevation=-32
            result=simulate(m,s,rot,f,args.cycles,args.speed,viewer,d,args.mode=="feedback")
    else:
        result=simulate(m,s,rot,f,args.cycles,args.speed,feedback=args.mode=="feedback")
    if result is None:
        return
    a,report['simulation']=result
    folder=Path(__file__).parent/'results'
    folder.mkdir(exist_ok=True)
    name=folder/(args.mode+("_view" if args.view else ""))
    np.savetxt(name.with_suffix('.csv'),a,delimiter=',',fmt='%.7f',
               header='t_s,dx_mm,dy_mm,dz_mm,joint_rms_deg,shape_rms_mm,contacts',comments='')
    msg=json.dumps(report,indent=2)
    name.with_suffix('.json').write_text(msg,encoding='utf8')
    print(msg)

if __name__=='__main__':
    main()
