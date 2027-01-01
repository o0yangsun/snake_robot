"""Sample MuJoCo state, not reference poses. All saved frames use captured qpos."""
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from rig40 import build,junction,start,geometry,png

OUT=Path(__file__).parent/'results'/'phase1'
OUT.mkdir(exist_ok=True,parents=True)
class Log:
    def __init__(self,m,path):
        self.m=m
        self.path=OUT/path
        self.path.mkdir(exist_ok=True,parents=True)
        self.root=m.body('head').id
        self.first=m.body('head').geomadr[0]
        self.rows=[]
        self.states=[]
        self.depth=[]
        self.force=np.empty(6)
        self.maxdepth=0
        self.peak_state=None
        self.max_angle=0.
        self.max_torque=0.
        self.sat=0
        self.samples=0

    def advance(self,d,cmd,n=10):
        m=self.m
        d.ctrl[:]=np.clip(cmd,-np.pi/2,np.pi/2)
        for _ in range(n):
            mj.mj_step(m,d)
            c=d.contact
            peak=0
            if len(c):
                wall=(c.geom[:,0]<self.first)|(c.geom[:,1]<self.first)
                if wall.any(): peak=max(0.,-1000*c.dist[wall].min())
            if peak>self.maxdepth:
                self.maxdepth=peak
                self.peak_state=d.qpos.copy()
                self.peak_time=d.time
            self.depth.append(peak)
            self.max_angle=max(self.max_angle,float(abs(d.qpos[7:]).max()))
            self.max_torque=max(self.max_torque,float(abs(d.actuator_force).max()))
            self.sat+=int(np.count_nonzero(abs(d.actuator_force)>=5.99999))
            self.samples+=40
        if any(x.number for x in d.warning) or not np.isfinite(d.qpos).all():
            raise RuntimeError('MuJoCo unstable')

    def record(self,d,shift=0,psi=0,offset=0):
        m=self.m
        mj.mj_forward(m,d)
        force=0.
        for i,pair in enumerate(d.contact.geom):
            if min(pair)<self.first:
                mj.mj_contactForce(m,d,i,self.force)
                force+=self.force[0]
        # Spatial angular velocity projected onto each actual link's longitudinal axis.
        v=np.empty(6)
        roll=[]
        for j in range(self.root+3,self.root+38):
            mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,j,v,1)
            roll.append(v[2])
        x=d.xpos[self.root:]
        self.rows.append([d.time,*list(d.subtree_com[self.root]*1000),*(1000*x[[0,20,-1]].ravel()),
                          shift,psi,offset,np.mean(roll),force,max(self.depth[-10:],default=0),
                          *d.ctrl,*d.qpos[7:],*d.actuator_force])
        self.states.append(d.qpos.copy())

    def finish(self,extra):
        a=np.asarray(self.rows)
        fields='t,com_x,com_y,com_z,head_x,head_y,head_z,mid_x,mid_y,mid_z,tail_x,tail_y,tail_z,shift_mm,psi_rad,offset_rad,roll_rad_s,normal_N,depth_mm'
        fields+=','.join(['']+[f'{key}{j+1}' for key in ['cmd_rad_','actual_rad_','torque_Nm_'] for j in range(40)])
        np.savetxt(self.path/'trace.csv',a,fmt='%.7f',delimiter=',',header=fields,comments='')
        np.savez_compressed(self.path/'states.npz',qpos=self.states,t=a[:,0],depth=self.depth,
                            peak=self.peak_state if self.peak_state is not None else self.states[0])
        result=dict(extra,peak_mm=float(self.maxdepth),peak_s=getattr(self,'peak_time',0),
                    p95_mm=float(np.percentile(self.depth,95)),max_deg=float(np.degrees(self.max_angle)),
                    peak_Nm=self.max_torque,saturated_fraction=self.sat/self.samples,
                    tracking_rms_deg=float(np.degrees(np.mean((a[:,19:59]-a[:,59:99])**2)**.5)))
        result['limits_ok']=bool(result['peak_mm']<3 and result['p95_mm']<1 and result['max_deg']<=90 and self.max_torque<=6.00001)
        (self.path/'metrics.json').write_text(json.dumps(result,indent=2))
        print(self.path.name,json.dumps(result),flush=True)
        return result

def straight(name,r,p,w,tee=False):
    m=junction() if tee else build()
    log=Log(m,name)
    d,a,phase,rms=start(m,r,p,-.65 if tee else 1.)
    s=geometry(m)[0]
    az=[]
    for k in range(1101):
        t=k/100
        psi=w*max(0,t-3)
        log.record(d,psi=psi)
        yz=d.xanchor[1:,1:]-[0,.2]
        az.append(np.angle(np.mean((yz[:,0]+1j*yz[:,1])*np.exp(1j*s/np.hypot(r,p/(2*np.pi))))))
        if k<1100: log.advance(d,a*np.sin(phase+psi))
    rows=np.array(log.rows)[300:]
    dx=rows[-1,1]-rows[0,1]
    angle=np.trapezoid(rows[:,16],rows[:,0])
    rotation=np.unwrap(az)[-1]-np.unwrap(az)[300]
    return log.finish(dict(radius=r,pitch=p,w=w,tee=tee,fk_rms_mm=rms,dx_mm=dx,
             roll_rad=angle,azimuth_rad=rotation,axis=abs(dx/angle) if w else None,
             rot=abs(rotation/angle) if w else None,command_axis=abs(dx/(8*w)) if w else None,
             quarters_mm=np.diff(rows[::200,1]).tolist()))

if __name__=='__main__':
    import sys
    name,r,p,w=sys.argv[1:5]
    straight(name,float(r),float(p),float(w),len(sys.argv)>5)
