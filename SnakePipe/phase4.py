"""Phase 4 playback, numerical audit, screenshots and command-line dispatch."""
from datetime import datetime
from pathlib import Path
import subprocess,time,sys,json
import numpy as np
import mujoco as mj
from diameter40 import ROOT,make,run
from rig40 import png
from audit_diameter import audit,verify

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def capture(name,record=False):
    path=ROOT/name
    meta=read(path/'metrics.json')
    gap=0
    data=np.load(path/'states.npz')
    tr=np.loadtxt(path/'trace.csv',delimiter=',',skiprows=1)
    m=make()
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
            cam.azimuth=108 if label.startswith("rim") else 90
            cam.elevation=el
            cam.distance=dist
            cam.lookat[:]=pos
            r.update_scene(d,camera=cam,scene_option=opt)

            png(path/(label+'.png'),r.render())
        for k,i in enumerate(indices):
            pos=[tr[i,1]/1000,gap*.0005,.2]
            frame('stage%d'%k,data['qpos'][i],pos,1.31,-73)
            if 0<k<4:
                frame('rim%d'%k,data['qpos'][i],[0,gap*.0005,.2],.62,-48)
        if record:
            for sec in range(int(t[-1])+1):
                i=np.argmin(abs(t-sec))
                frame('sec%03d'%sec,data['qpos'][i],[tr[i,1]/1000,gap*.0005,.2],1.31,-83)
        frame('peak',data['peak'],[0,gap*.0005,.2],.72,-75)
    (path/'times.json').write_text(json.dumps(t[indices].tolist()))

def replay(name):
    import mujoco.viewer
    p=ROOT/name
    m=make()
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
    subprocess.run([sys.executable,str(Path(__file__).with_name('plot_diameter.py')),*names],check=True)


if __name__=='__main__':
    verify()
    for name in sys.argv[1:]:
        audit(name)
        capture(name)
    if sys.argv[1:]: charts(sys.argv[1:])
