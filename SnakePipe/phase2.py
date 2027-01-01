"""Phase 2 playback, numerical audit, screenshots and command-line dispatch."""
from presets import preset
from datetime import datetime
from pathlib import Path
import subprocess,time,sys,json
import numpy as np
import mujoco as mj
from shear40 import ROOT,make,run
from rig40 import png
from audit_shear import audit,verify

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def rings(r,m):
    # Coloured bands repeat the exact original faces at the open ends for visibility only.
    for i in range(64):
        j=m.geom('wall_%d_%d'%(-1 if i<32 else 1,i%32)).id
        p=m.geom_pos[j].copy()
        p[0]=-.009 if i<32 else .009
        p[2]+=.20
        rot=np.zeros(9)
        mj.mju_quat2Mat(rot,m.geom_quat[j])
        color=[.18,.58,1,.35] if i<32 else [1,.38,.18,.35]
        mj.mjv_initGeom(r.scene.geoms[r.scene.ngeom],mj.mjtGeom.mjGEOM_BOX,
                        np.array([.009,.0041,m.geom_size[j,2]]),p,rot,np.array(color,np.float32))
        r.scene.ngeom+=1

def capture(name,record=False):
    path=ROOT/name
    meta=read(path/'metrics.json')
    gap=meta['gap']
    data=np.load(path/'states.npz')
    tr=np.loadtxt(path/'trace.csv',delimiter=',',skiprows=1)
    m=make(gap)
    d=mj.MjData(m)
    t=data['t']
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    opt=mj.MjvOption()
    opt.sitegroup[:]=0
    opt.geomgroup[5]=0
    indices=[0]+[int(np.argmin(abs(tr[:,i]))) for i in (4,7,10)]+[len(t)-1]
    if meta['reason']!='cleared': indices=np.linspace(0,len(t)-1,5,dtype=int).tolist()
    with mj.Renderer(m,560,1500) as r:
        def frame(label,q,pos,dist,el):
            d.qpos[:]=q
            mj.mj_forward(m,d)
            cam.azimuth=90
            cam.elevation=el
            cam.distance=dist
            cam.lookat[:]=pos
            r.update_scene(d,camera=cam,scene_option=opt)
            rings(r,m)
            png(path/(label+'.png'),r.render())
        for k,i in enumerate(indices):
            pos=[tr[i,1]/1000,gap*.0005,.2]
            frame('stage%d'%k,data['qpos'][i],pos,1.31,-83)
            if 0<k<4:
                frame('rim%d'%k,data['qpos'][i],[0,gap*.0005,.2],.54,-68)
        if record:
            for sec in range(int(t[-1])+1):
                i=np.argmin(abs(t-sec))
                frame('sec%03d'%sec,data['qpos'][i],[tr[i,1]/1000,gap*.0005,.2],1.31,-83)
        frame('peak',data['peak'],[0,gap*.0005,.2],.72,-75)
    (path/'times.json').write_text(json.dumps(t[indices].tolist()))

def replay(name):
    import mujoco.viewer
    p=ROOT/name
    m=make(read(p/'metrics.json')['gap'])
    d=mj.MjData(m)
    a=np.load(p/'states.npz')
    q,t=a['qpos'],a['t']
    with mujoco.viewer.launch_passive(m,d,show_left_ui=False,show_right_ui=False) as v:
        v.opt.geomgroup[5]=0
        v.opt.sitegroup[:]=0
        v.cam.distance=1.95
        v.cam.azimuth=90
        v.cam.elevation=-72
        start=time.monotonic()
        while v.is_running():
            i=np.searchsorted(t,((time.monotonic()-start)*2)%t[-1])
            with v.lock():
                d.qpos[:]=q[i]
                d.time=t[i]
                mj.mj_forward(m,d)
                v.cam.lookat[:]=d.subtree_com[m.body('head').id]
            v.sync()
            time.sleep(.015)

def charts(names):
    subprocess.run([sys.executable,str(Path(__file__).with_name('plot_shear.py')),*names],check=True)

def main(args):
    if args.replay:
        return replay(args.replay)
    name=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_shear'
    verify()
    if args.paper:
        run(name,args.gap,w=1.2506,mode='paper',duration=155)
    else:
        key=read(preset(ROOT/'best.json'))[str(args.gap)] if args.preset=='h2' else args.preset
        p=read(preset(ROOT/key/'metrics.json'))
        fields='w width scale lead cap fade mode duration offset x0 steer brake'.split()
        run(name,args.gap,**{k:p[k] for k in fields if k in p})
    audit(name)
    capture(name,args.record)
    charts([name])
    if args.record:
        from movie_shear import movie
        movie(name)
    if not args.headless: replay(name)

if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        if not (ROOT/arg/'audit.json').exists(): audit(arg)
        capture(arg)
    charts(sys.argv[1:])
