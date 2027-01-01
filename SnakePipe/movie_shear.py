"""Encode true MuJoCo states. Run with the mujoco interpreter and OpenCV."""
from shear40 import ROOT,make,mj,np,json
import subprocess,sys
def movie(name):
    folder=ROOT/name
    state=np.load(folder/'states.npz')
    t=state['t']
    m=make(json.loads((folder/'metrics.json').read_text())['gap'])
    d=mj.MjData(m)
    opt=mj.MjvOption()
    opt.sitegroup[:]=0
    opt.geomgroup[5]=0
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth=90
    cam.elevation=-68
    cam.distance=1.82
    encoder="""import cv2,sys,numpy as np
out=cv2.VideoWriter(sys.argv[1],cv2.VideoWriter_fourcc(*'mp4v'),15,(960,540))
assert out.isOpened()
for i in range(int(sys.argv[2])):
    a=sys.stdin.buffer.read(960*540*3)
    img=cv2.cvtColor(np.frombuffer(a,np.uint8).reshape(540,960,3),cv2.COLOR_RGB2BGR)
    cv2.putText(img,'40 DOF   /   SHEAR         %.1f s    6x'%(i*.4),(23,38),cv2.FONT_HERSHEY_SIMPLEX,.65,(234,229,200),1,cv2.LINE_AA)
    out.write(img)
out.release()
c=cv2.VideoCapture(sys.argv[1])
assert int(c.get(cv2.CAP_PROP_FRAME_COUNT))==int(sys.argv[2]) and c.read()[0]
c.release()
"""
    times=np.arange(0,t[-1]+.01,.4)
    with mj.Renderer(m,540,960) as r:
        proc=subprocess.Popen([sys.executable,'-c',encoder,str(folder/'motion.mp4'),str(len(times))],stdin=subprocess.PIPE)
        try:
            for sec in times:
                index=int(np.argmin(abs(t-sec)))
                d.qpos[:]=state['qpos'][index]
                mj.mj_forward(m,d)
                cam.lookat[:]=d.subtree_com[m.body('head').id]
                r.update_scene(d,camera=cam,scene_option=opt)
                from phase2 import rings
                rings(r,m)
                proc.stdin.write(r.render().tobytes())
        finally:
            proc.stdin.close()
        assert proc.wait()==0
    print('Verified',len(times),'frames')
if __name__=='__main__': movie(sys.argv[1])
