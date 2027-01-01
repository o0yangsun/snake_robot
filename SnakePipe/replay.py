"""PyCharm Run to view target poses. Head frame fixed for visualization."""
import time
import sys
from pathlib import Path
import mujoco as mj
import numpy as np

out = Path(__file__).parent/'results'
case = 'blockage3'  # junction3 / shear3 / diameter3 / diameter4 / fig93 / fig94
m = mj.MjModel.from_xml_path(str(out/'snake.xml'))
d = mj.MjData(m)
rows = np.loadtxt(out/(case+'.csv'),delimiter=',',skiprows=1)
m.geom_rgba[::2] = [.08,.52,.63,1]
m.geom_rgba[1::2] = [.78,.87,.9,1]
m.geom_rgba[0] = [1,.45,.1,1]

def pose(i):
    d.qpos[7:] = np.radians(rows[i,7:])
    mj.mj_forward(m,d)
    return d.geom_xpos.mean(axis=0)

if __name__ == '__main__':
    if '--check' in sys.argv:
        for i in range(0,len(rows),10):
            pose(i)
            assert np.allclose(np.linalg.norm(np.diff(d.xpos[1:],axis=0),axis=1),.07)
        print('PASS: forward kinematics, 70 mm spacing')
    else:
        import mujoco.viewer
        pose(0)
        with mujoco.viewer.launch_passive(m,d,show_left_ui=False,show_right_ui=False) as view:
            view.cam.distance = 2.5
            start = time.monotonic()
            while view.is_running():
                t = (time.monotonic()-start)%rows[-1,1]
                with view.lock():
                    view.cam.lookat[:] = pose(np.searchsorted(rows[:,1],t))
                view.sync()
                time.sleep(.015)
