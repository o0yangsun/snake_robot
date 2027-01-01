"""Straight horizontal pipe. Run in PyCharm for contact replay or --test for measurements."""
from pathlib import Path
import time, sys, json
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from model import BODY, small, angles

out = Path(__file__).parent/'results'
u,v = (angles([small.wind],BODY,a) for a in (0,np.pi/2))
DT = .002
START = 2.
DURATION = 8.

def pipe(mu=.27,faces=48,dt=DT):
    xml = (out/'snake.xml').read_text()
    xml = xml.replace('gravity="0 0 0"', 'gravity="0 0 -9.81"').replace('timestep=".002"',f'timestep="{dt}"')
    params = f'condim="{3 if mu else 1}" friction="{mu} .0001 .00001" solref=".006 1"'
    xml = xml.replace('contype="0" conaffinity="0"', 'contype="1" conaffinity="2" '+params)
    walls = []
    for i in range(faces):
        a = i*2*np.pi/faces
        y,z = .102*np.cos(a),.102*np.sin(a)
        walls.append(f'<geom type="box" pos="0 {y} {z}" euler="{360*i/faces} 0 0" size="2 .005 {.098*np.tan(np.pi/faces)}" contype="2" conaffinity="1" {params} rgba=".25 .65 .83 .08"/>')
    # External reference marks every 100 mm, visual only.
    for j in range(-14,15):
        walls.append(f'<geom type="box" pos="{j/10} 0 -.115" size=".002 .01 {.012 if j%5==0 else .006}" contype="0" conaffinity="0" rgba=".6 .75 .87 1"/>')
    xml = xml.replace('<worldbody>','<worldbody>'+''.join(walls))
    m = mj.MjModel.from_xml_string(xml)
    m.geom_rgba[-37::2] = [.05,.66,.73,1]
    m.geom_rgba[-37] = [1,.38,.06,1]
    return m

def ends(d):
    return np.vstack([d.xpos[1:],2*d.geom_xpos[-1]-d.xpos[-1]])

def initial(m):
    d = mj.MjData(m)
    d.qpos[7:] = .72*u
    mj.mj_forward(m,d)
    p = ends(d)
    p -= p.mean(0)
    R = np.linalg.svd(p,full_matrices=False)[2]
    if R[0]@p[-1]<0: R[0] *= -1
    R[2] = np.cross(R[0],R[1])
    def orient(b):
        return Rotation.from_rotvec([0,*b[:2]]).as_matrix()@R
    def residual(b):
        return np.linalg.norm((p@orient(b).T)[:,1:]-b[2:4],axis=1)-b[4]
    fit = least_squares(residual,[0,0,0,0,.05]).x
    A = orient(fit)
    d.qpos[:3] = A@p[0]-[0,*fit[2:4]]
    d.qpos[3:7] = np.roll(Rotation.from_matrix(A).as_quat(),1)
    mj.mj_forward(m,d)
    assert np.linalg.norm(ends(d)[:,1:],axis=1).max() < .069
    return d

def drive(t,w):
    phase = w*max(0,t-START)
    return (.72+.28*min(t,1))*(u*np.cos(phase)+v*np.sin(phase))

def measure(m,w):
    d = initial(m)
    rows = []
    dt = m.opt.timestep
    for k in range(round((START+DURATION)/dt)+1):
        t = k*dt
        d.ctrl[:] = drive(t,w)
        mj.mj_step(m,d)
        if k%round(.01/dt)==0:
            p = ends(d)
            rows.append([t,d.subtree_com[1,0]*1000,d.ncon,
                         (np.linalg.norm(p[:,1:],axis=1).max()-.069)*1000,
                         np.max(abs(d.actuator_force)), np.max(abs(p[:,0])),
                         np.degrees(np.max(abs(d.qpos[7:])))])
    a = np.array(rows)
    assert not any(x.number for x in d.warning) and np.isfinite(a).all() and d.time>=START+DURATION and np.max(a[:,5])<1.97
    b = a[a[:,0]>=START]
    dx = b[-1,1]-b[0,1]
    return a,dict(dx_mm=float(dx),speed_mm_s=float(dx/DURATION),
                  mm_per_rad=float(dx/(w*DURATION)) if w else None,
                  mean_contacts=float(b[:,2].mean()),max_radial_excess_mm=float(b[:,3].max()),
                  max_torque_Nm=float(b[:,4].max()),max_angle_deg=float(b[:,6].max()))

def test():
    report = {}
    for name,mu,n,dt,w in [('hold',.27,48,DT,0),('positive',.27,48,DT,1),
                          ('negative',.27,48,DT,-1),('smooth',0,48,DT,1),
                          ('fine',.27,96,.001,1)]:
        a,r = measure(pipe(mu,n,dt),w)
        report[name] = r
        print(name,r,flush=True)
        np.savetxt(out/('contact_'+name+'.csv'),a,delimiter=',',comments='',fmt='%.7f',
                   header='t_s,com_x_mm,contacts,radial_excess_mm,torque_Nm,max_abs_x_m,max_abs_angle_deg')
    assert report['negative']['dx_mm'] < 0 < report['positive']['dx_mm']
    assert abs(report['hold']['dx_mm']) < 1
    assert abs(report['smooth']['dx_mm']) < .1*report['positive']['dx_mm']
    assert abs(report['fine']['dx_mm']/report['positive']['dx_mm']-1)<.1
    (out/'contact.json').write_text(json.dumps(report,indent=2))

def watch():
    import mujoco.viewer
    m = pipe()
    d = initial(m)
    with mujoco.viewer.launch_passive(m,d,show_left_ui=False,show_right_ui=False) as view:
        view.cam.distance = 2.55
        view.cam.azimuth = 90
        view.cam.elevation = -18
        start = time.monotonic()
        while view.is_running():
            with view.lock():
                for _ in range(8):
                    d.ctrl[:] = drive(d.time,-1)
                    mj.mj_step(m,d)
                view.cam.lookat[:] = [0,0,0]
                if d.time>=START+DURATION:
                    mj.mj_resetData(m,d)
                    d.qpos[:] = initial(m).qpos
                    mj.mj_forward(m,d)
                    start = time.monotonic()
            view.sync()
            time.sleep(max(0,start+d.time-time.monotonic()))

if __name__ == '__main__':
    test() if '--test' in sys.argv else watch()
