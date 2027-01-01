"""Two cameras, one recorded trajectory. No interpolation or commanded poses."""
from block40 import ROOT,make,mj,np
from pathlib import Path
import subprocess,sys,shutil,json

def movie(name):
    path=ROOT/name
    state=np.load(path/'states.npz')
    t=state['t']
    out=path/'motion.mp4'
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
    times=np.arange(0,t[-1]+.2999,.30).clip(max=t[-1])
    encoder="""
import cv2,sys,numpy as np,subprocess
ff,out,n=sys.argv[1:]
p=subprocess.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r','20','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',out],stdin=subprocess.PIPE)
for i in range(int(n)):
    sec=float(np.frombuffer(sys.stdin.buffer.read(8),np.float64)[0])
    a=np.frombuffer(sys.stdin.buffer.read(960*720*3),np.uint8).reshape(720,960,3).copy()
    for y,title in [(0,'FIG 10C    /    40 JOINTS      +X   >'),(360,'FIXED VIEW    /    HALF-PIPE OBSTRUCTION')]:
        a[y:y+44]=[10,33,48]
        cv2.putText(a,title,(22,y+29),0,.64,(186,228,236),1,cv2.LINE_AA)
    cv2.putText(a,'%05.2f s     6x'%sec,(745,30),0,.72,(112,239,212),2,cv2.LINE_AA)
    cv2.putText(a,'10 mm plate',(773,390),0,.68,(255,145,80),1,cv2.LINE_AA)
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
    proc=subprocess.Popen([sys.executable,'-c',encoder,str(ff),str(out),str(len(times))],stdin=subprocess.PIPE)
    with mj.Renderer(m,360,960) as r:
        for sec in times:
            i=np.argmin(abs(t-sec))
            d.qpos[:]=state['qpos'][i]
            mj.mj_forward(m,d)
            proc.stdin.write(t[i].tobytes())
            for azi,el,dist,pos in [(90,-90,1.31,[d.subtree_com[m.body('head').id,0],0,.2]),(112,-53,.51,[0,0,.2])]:
                cam.azimuth=azi
                cam.elevation=el
                cam.distance=dist
                cam.lookat[:]=pos
                r.update_scene(d,camera=cam,scene_option=opt)
                proc.stdin.write(r.render().tobytes())
    proc.stdin.close()
    assert proc.wait()==0

if __name__=='__main__': movie(sys.argv[1])
