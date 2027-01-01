"""Run in PyCharm to record the original Snake_Robot_Gait model. No files written to the source tree."""
from pathlib import Path
import xml.etree.ElementTree as ET
import json, struct, zlib
import numpy as np
import mujoco as mj

src = Path(__file__).resolve().parents[1] / 'Snake_Robot_Gait' / 'mujoco_model'
if (Path(__file__).parent/'original40').is_dir():
    src = Path(__file__).parent/'original40'
import os
src = Path(os.environ.get('SNAKE_ROBOT_MODEL_DIR', src)).expanduser().resolve()
out = Path(__file__).parent/'results'/'snake40'
out.mkdir(exist_ok=True,parents=True)
def build():
    a,b = [ET.parse(src/f'Snake_Robot_o40_{name}.xml') for name in ('pipe6','pipe194')]
    for key in [".//body[@name='head']",'actuator']:
        assert [(e.tag,e.attrib) for e in a.find(key).iter()] == [(e.tag,e.attrib) for e in b.find(key).iter()]
    m = mj.MjModel.from_xml_path(str(src/'Snake_Robot_o40_pipe194.xml'))
    assert m.nu==40 and m.opt.timestep==.001
    m.vis.global_.offwidth=1800
    m.vis.global_.offheight=540
    m.vis.quality.offsamples=2
    m.vis.map.znear=.0005
    # Appearance only. Leave all meshes, masses, contacts, solver and servo gains intact.
    for i,body in enumerate(m.geom_bodyid):
        if body==m.body('hollow_cylinder').id: m.geom_rgba[i]=[.18,.6,.82,.055]
        elif body>=m.body('head').id:
            m.geom_rgba[i]=[1,.42,.09,1] if body==m.body('head').id else ([.18,.66,.78,1] if body%2 else [.88,.93,.98,1])
    m.geom_group[m.geom('floor').id]=5
    m.vis.headlight.ambient[:]=.31
    return m

def png(path,a):
    def chunk(k,p):
        return struct.pack('>I',len(p))+k+p+struct.pack('>I',zlib.crc32(k+p))
    h,w,_=a.shape
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>2I5B',w,h,8,2,0,0,0))+
                     chunk(b'IDAT',zlib.compress(b''.join(b'\0'+row.tobytes() for row in a)))+chunk(b'IEND',b''))

def shot(r,m,d,name,detail=False):
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:]=[d.body('head').xpos[0]-.38 if detail else 0,0,.2]
    cam.azimuth=66 if detail else 90
    cam.elevation=-20 if detail else -6
    cam.distance=.61 if detail else 1.31
    opt=mj.MjvOption()
    opt.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT]=False
    opt.sitegroup[:]=0
    opt.geomgroup[5]=0
    r.update_scene(d,camera=cam,scene_option=opt)
    for j in range(-16,17):
        g=r.scene.geoms[r.scene.ngeom]
        mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_BOX,np.array([.002,.002,.017 if j%5==0 else .008]),
                        np.array([j/10,0,.04]),np.eye(3).ravel(),np.array([.45,.69,.8,1],np.float32))
        r.scene.ngeom+=1
    png(out/(name+'.png'),r.render())

def run(m,w,name,r=None):
    d=mj.MjData(m)
    d.qpos[:7]=[1.35,0,.2,np.sqrt(.5),0,np.sqrt(.5),0]
    root=m.body('head').id
    # Eq. 3 on the original alternating axes, 68.5 mm mean spacing.
    b=501/(2*np.pi)
    tau=b/(69**2+b*b)
    amp=2*69/b*np.sin(tau*68.5)
    phase=np.arange(40)*tau*68.5+np.arange(40)%2*np.pi/2
    rows=[]
    peak=0
    for k in range(11001):
        t=k*.001
        d.ctrl[:]=amp*min(1,t/2)*np.sin(phase+w*max(0,t-3))
        if k%10==0:
            mj.mj_forward(m,d)
            x=d.xpos[root:]
            rows.append([t,d.subtree_com[root,0]*1000,*list(x[[0,20,-1],0]*1000),
                         1000*np.linalg.norm(x[:,1:]-[0,.2],axis=1).max(),np.max(abs(d.actuator_force)),d.ncon,
                         np.degrees(np.max(abs(d.qpos[7:]))),*d.qpos[7:]])
            if k>=3000 and rows[-1][5]>peak:
                peak=rows[-1][5]
                state=d.qpos.copy()
                peak_t=t
                worst=m.body(root+int(np.argmax(np.linalg.norm(x[:,1:]-[0,.2],axis=1)))).name
            if r and k in (3000,7000,11000):
                shot(r,m,d,name+'_'+str(k//1000)+'s')
                if k==11000: shot(r,m,d,name+'_detail',True)
        if k<11000: mj.mj_step(m,d)
    if r:
        check=mj.MjData(m)
        check.qpos[:]=state
        mj.mj_forward(m,check)
        shot(r,m,check,name+'_max_radius')
    a=np.asarray(rows)
    assert np.isfinite(a).all() and not any(v.number for v in d.warning) and abs(d.time-11)<1e-6
    np.savetxt(out/(name+'.csv'),a,delimiter=',',fmt='%.7f',comments='',header='time_s,com_mm,head_mm,mid_mm,tail_mm,radius_mm,torque_Nm,contacts,peak_deg,'+','.join('q%d_rad'%j for j in range(1,41)))
    a=a[300:]
    dx=a[-1,1:5]-a[0,1:5]
    fit=np.linalg.lstsq(np.stack([np.sin(phase),np.cos(phase)],axis=1),a[:,9:].T,rcond=None)[0]
    measured=np.unwrap(np.arctan2(fit[1],fit[0]))
    delta=measured[-1]-measured[0]
    result=dict(worst_body=worst,peak_radius_time_s=peak_t,displacement_mm=dx.tolist(),command_rad=w*8,fitted_phase_rad=float(delta),
                mm_per_command_rad=float(abs(dx[0]/(w*8))) if w else None,
                max_axis_distance_mm=float(a[:,5].max()),peak_Nm=float(a[:,6].max()),peak_deg=float(a[:,8].max()))
    print(name,result,flush=True)
    return result

if __name__=='__main__':
    m=build()
    report={}
    with mj.Renderer(m,540,1800) as r:
        report['positive']=run(m,1,'positive',r)
        report['negative']=run(m,-1,'negative',r)
    report['hold']=run(m,0,'hold')
    (out/'summary.json').write_text(json.dumps(report,indent=2))
