"""Render saved dynamical states with a fixed camera and event close-ups."""
from experiment import *
from rig40 import png
def render(name,record=False):
    path=OUT/name
    meta=json.loads((path/'metrics.json').read_text())
    turn='shift_mm' in meta
    m=junction() if turn or meta.get('tee') else build()
    d=mj.MjData(m)
    data=np.load(path/'states.npz')
    t=data['t']
    frames=data['qpos']
    opt=mj.MjvOption()
    opt.sitegroup[:]=0
    opt.geomgroup[5]=0
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth=90
    cam.elevation=-89 if turn else -8
    cam.distance=2.45 if turn else 1.36
    cam.lookat[:]=[-1 if turn else (-1.55 if meta.get('tee') else 0),.6 if turn else 0,.2]
    def image(r,q,label):
        d.qpos[:]=q
        mj.mj_forward(m,d)
        r.update_scene(d,camera=cam,scene_option=opt)
        for j in range(-32,36):
            for direction in range(2 if turn and j>0 else 1):
                g=r.scene.geoms[r.scene.ngeom]
                size=.016 if j%5==0 else .007
                if turn:
                    pos=[.18,j*.1,.2] if direction else [j*.1,-.18,.2]
                    extent=[size,.002,.002] if direction else [.002,size,.002]
                else:
                    pos=[j*.1,0,.025]
                    extent=[.002,.002,size]
                mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_BOX,np.array(extent),np.array(pos),np.eye(3).ravel(),np.array([.39,.65,.76,1],np.float32))
                r.scene.ngeom+=1
        png(path/(label+'.png'),r.render())
    idx=np.linspace(np.argmin(abs(t-3)),len(t)-1,5 if turn else 3).astype(int)
    if record:
        idx=np.unique(np.r_[idx,np.searchsorted(t,np.arange(0,t[-1],1))])
    with mj.Renderer(m,1080 if turn else 540,1800) as r:
        for i in idx:
            if turn:
                cam.distance=4.35
                cam.lookat[:]=[-.72,1.28,.2]
            image(r,frames[i],f'frame_{t[i]:06.2f}s')
        if turn:
            cam.lookat[:]=[0,.12,.2]
            cam.distance=.99
            for j,i in enumerate(idx):
                image(r,frames[i],f'corner_{j}')
        else:
            d.qpos[:]=frames[-1]
            mj.mj_forward(m,d)
            cam.lookat[:]=[d.body('head').xpos[0]-.36,0,.2]
            cam.distance=.63
            cam.azimuth=66
            cam.elevation=-20
            image(r,frames[-1],'head')
        if turn:
            trace=np.loadtxt(path/'trace.csv',delimiter=',',skiprows=1)
            for j,i in enumerate([idx[0],np.argmin(abs(trace[:,5]-220)),
                                  np.argmin(abs(trace[:,7])+abs(trace[:,8])),
                                  np.argmin(abs(trace[:,10])+abs(trace[:,11])),idx[-1]]):
                d.qpos[:]=frames[i]
                mj.mj_forward(m,d)
                pts=d.geom_xpos[-41:]
                cam.lookat[:]=(pts.min(0)+pts.max(0))/2
                cam.azimuth=135
                cam.elevation=-34
                cam.distance=2.12
                image(r,frames[i],f'stage_{j}_{t[i]:06.2f}s')
            cam.azimuth=90
            cam.elevation=-89
        d.qpos[:]=data['peak']
        mj.mj_forward(m,d)
        if d.ncon:
            cam.lookat[:]=d.contact[int(np.argmin(d.contact.dist))].pos
        cam.distance=.55
        image(r,data['peak'],'peak')
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]: render(name)
