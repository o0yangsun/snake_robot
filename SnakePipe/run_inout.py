"""Run in PyCharm. Saved raw state replay is the default."""
from presets import preset
import argparse,json,sys,subprocess
from datetime import datetime
from pathlib import Path
from inout40 import ROOT,run,make,mj,np
from audit_inout import verify,audit
from movie_inout import movie
import time

def replay(name):
    import mujoco.viewer
    m=make()
    d=mj.MjData(m)
    z=np.load(ROOT/name/'states.npz')
    q,t=z['qpos'],z['t']
    with mujoco.viewer.launch_passive(m,d,show_left_ui=False,show_right_ui=False) as v:
        v.opt.geomgroup[5]=0
        v.opt.sitegroup[:]=0
        v.cam.distance=1.95
        v.cam.azimuth=110
        v.cam.elevation=-22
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
    subprocess.run([sys.executable,str(Path(__file__).with_name('plot_inout.py')),*names],check=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preset',default=json.loads((preset(ROOT/'best.json')).read_text())['F'])
    ap.add_argument('--solve',action='store_true')
    ap.add_argument('--headless',action='store_true')
    ap.add_argument('--video',action='store_true')
    args=ap.parse_args()
    name=args.preset
    if args.solve:
        verify()
        p=json.loads((preset(ROOT/name/'metrics.json')).read_text())
        fields='speed x0 offset brake mult gain phase approach ff hand spin adjust bias elastic scale bound relax cut guard trim finish extra'.split()
        p.setdefault('hand',1.)
        name=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_inout'
        run(name,p['case'],**{k:p[k] for k in fields if k in p})
        audit(name)
    if args.video:
        movie(name)
        charts([name])
    if not args.headless: replay(name)
