from presets import preset
import sys
"""PyCharm entry point. Dynamics first, then optional playback of saved states."""
import argparse
import json
import time
from datetime import datetime
import numpy as np
from experiment import OUT,straight,build,junction
from turn import run
from frames import render
from audit40 import audit

def play(name):
    import mujoco as mj
    import mujoco.viewer
    meta=json.loads((preset(OUT/name/'metrics.json')).read_text())
    data=np.load(OUT/name/'states.npz')
    turn='shift_mm' in meta
    m=junction() if turn or meta.get('tee') else build()
    d=mj.MjData(m)
    frames,t=data['qpos'],data['t']
    with mujoco.viewer.launch_passive(m,d,show_left_ui=False,show_right_ui=False) as v:
        v.opt.geomgroup[5]=0
        v.opt.sitegroup[:]=0
        v.cam.distance=2.65 if turn else 2.18
        v.cam.azimuth=90
        v.cam.elevation=-85 if turn else -15
        start=time.monotonic()
        while v.is_running():
            now=((time.monotonic()-start)*(2 if turn else 1))%t[-1]
            i=int(np.searchsorted(t,now))
            with v.lock():
                d.qpos[:]=frames[i]
                d.time=t[i]
                mj.mj_forward(m,d)
                v.cam.lookat[:]=d.subtree_com[m.body('head').id]
            v.sync()
            time.sleep(.015)

def plot(name):
    import subprocess,sys
    from pathlib import Path
    exe=sys.executable
    r=subprocess.run([str(exe),str(Path(__file__).with_name('report40.py')),name])
    if r.returncode: print('Charts unavailable. Run report40.py with Matplotlib installed.')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--case',choices=['straight','junction','shear'],default='junction')
    ap.add_argument('--headless',action='store_true')
    ap.add_argument('--record',action='store_true',help='Also export a frame every second')
    ap.add_argument('--replay',help='Play an existing experiment folder for the selected case')
    ap.add_argument('--preset',default='h2',help='Repeat saved tuning parameters, e.g. h2')
    ap.add_argument('--paper',action='store_true',help='Original segment law for comparison')

    ap.add_argument('--gap',type=int,choices=[50,75,100],default=100)
    args=ap.parse_args()
    if args.case=='shear':
        from phase2 import main as shear
        return shear(args)
    if args.replay:
        play(args.replay)
        return
    key=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+args.case
    if args.case=='straight':
        for suffix,w in [('_hold',0),('_reverse',1),('',-1)]:
            straight(key+suffix,69,501,w)
            render(key+suffix,args.record)
            plot(key+suffix)
    else:
        if args.paper:
            run(key,40,24.2,.348,0,-.25,4000)
        else:
            params=json.loads((preset(OUT/args.preset/'metrics.json')).read_text())
            fields=['speed','axis','rot','offset','scale','gain','blend','bias','cruise','curve','lead','width','wave_scale','error_cap']
            run(key,x=params['initial_x'],limit=4550,**{p:params[p] for p in fields if p in params})
        audit(key)
        render(key,args.record)
        plot(key)
    print('Saved',OUT/key,flush=True)
    if not args.headless: play(key)
if __name__=='__main__': main()
