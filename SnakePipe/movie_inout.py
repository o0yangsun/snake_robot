"""Two cameras, one recorded trajectory. No interpolation or commanded poses."""
from inout40 import ROOT,make,mj,np
from pathlib import Path
import subprocess,sys,shutil,json

from rig40 import png
def render(r,m,d,cam,opt,close):
    xyz=d.xpos[-41:]
    low,high=xyz.min(0),xyz.max(0)
    if close:
        cam.azimuth=139
        cam.elevation=-22
        cam.distance=max(.78,2.4*float(np.max(abs(xyz[:,2]-.2)))+.15)
        cam.lookat[:]=[min(-.09,(low[0]+high[0])/2+.02) if high[0]<-.06 else -.09,0,.2]
    else:
        cam.azimuth=97
        cam.elevation=-18
        cam.distance=max(.83,(high[0]-low[0]+.38)/1.97, (np.linalg.norm((high-low)[1:])+.13)/.68)
        cam.lookat[:]=(low+high)/2+[0,0,.026]
    r.update_scene(d,camera=cam,scene_option=opt)
    for j in range(32):
        g=m.geom('wall_%d'%j)
        p=g.pos.copy()+[1.995,0,.2]
        rot=np.zeros(9)
        mj.mju_quat2Mat(rot,g.quat)
        mj.mjv_initGeom(r.scene.geoms[r.scene.ngeom],mj.mjtGeom.mjGEOM_BOX,
                        np.array([.005,.00155,g.size[2]]),p,rot,np.array([1,.55,.12,.72],np.float32))
        r.scene.ngeom+=1
    return r.render()
def movie(name):
    path=ROOT/name
    state=np.load(path/'states.npz')
    t=state['t']
    meta=json.loads((path/'metrics.json').read_text())
    case=meta['case']
    out=path/'motion.mp4'
    wrap=np.loadtxt(path/'wrap.csv',delimiter=',',skiprows=1)
    if case=='F' and wrap[:,3].max()>1.5:
        times0=[12.,t[-1]*.52,t[-1]]
    else:
        times0=t[-1]*np.array([.48,.78,1.])
    indices=[int(np.argmin(abs(t-z))) for z in times0]
    (path/'times.json').write_text(json.dumps(t[indices].tolist()))
    ff=next((Path(__file__).resolve().parent/'tools').glob('ffmpeg*.exe'),None) or shutil.which('ffmpeg')
    if not ff:
        import imageio_ffmpeg
        ff=imageio_ffmpeg.get_ffmpeg_exe()
    m=make()
    d=mj.MjData(m)
    opt=mj.MjvOption()
    opt.sitegroup[:]=0
    opt.geomgroup[5]=0
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    step=.30 if t[-1]>35 else .10
    times=np.arange(0,t[-1]+step-.0001,step).clip(max=t[-1])
    encoder="""
import cv2,sys,numpy as np,subprocess
ff,out,n,case,speed=sys.argv[1:]
p=subprocess.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r','20','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',out],stdin=subprocess.PIPE)
for i in range(int(n)):
    sec=float(np.frombuffer(sys.stdin.buffer.read(8),np.float64)[0])
    a=np.frombuffer(sys.stdin.buffer.read(960*720*3),np.uint8).reshape(720,960,3).copy()
    for y,title in [(0,'FIG 10'+case+'    /    40 JOINTS      INSIDE TO OUTSIDE'),(360,'OBLIQUE VIEW    /    PIPE END')]:
        a[y:y+44]=[10,33,48]
        cv2.putText(a,title,(22,y+29),0,.64,(186,228,236),1,cv2.LINE_AA)
    cv2.putText(a,'%05.2f s     %sx'%(sec,speed),(745,30),0,.72,(112,239,212),2,cv2.LINE_AA)
    cv2.putText(a,'ID 194   OD 200',(732,390),0,.68,(255,145,80),1,cv2.LINE_AA)
    p.stdin.write(a.tobytes())
    if i==int(n)//2: cv2.imwrite(out[:-4]+'.png',a[:,:,::-1])
p.stdin.close()
assert p.wait()==0
c=cv2.VideoCapture(out)
count=0
while True:
    ok,a=c.read()
    if not ok: break
    assert a.shape==(720,960,3) and a[80:320].max()>80
    count+=1
assert count==int(n)
print('Decoded',count,'frames')
"""
    proc=subprocess.Popen([sys.executable,'-c',encoder,str(ff),str(out),str(len(times)),case,str(round(step*20))],stdin=subprocess.PIPE)
    with mj.Renderer(m,360,960) as r:
        for k,i in enumerate(indices):
            d.qpos[:]=state['qpos'][i]
            mj.mj_forward(m,d)
            for close in [False,True]:
                png(path/(('close' if close else 'wide')+str(k)+'.png'),render(r,m,d,cam,opt,close))
        for sec in times:
            i=np.argmin(abs(t-sec))
            d.qpos[:]=state['qpos'][i]
            mj.mj_forward(m,d)
            proc.stdin.write(t[i].tobytes())
            for close in [False,True]:
                proc.stdin.write(render(r,m,d,cam,opt,close).tobytes())
    proc.stdin.close()
    assert proc.wait()==0

if __name__=='__main__': movie(sys.argv[1])
