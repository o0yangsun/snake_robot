"""Run with the PyCharm mujoco interpreter. Outputs are local to this folder."""
from pathlib import Path
import json
import mujoco as mj
from model import *

out = Path(__file__).parent/'results'
out.mkdir(exist_ok=True)

def mechanism():
    # Floating chain, 37 links. No wall or gravity. SI units.
    xml = '<mujoco><option gravity="0 0 0" timestep=".002" integrator="implicitfast"/><worldbody>'
    xml += '<body><freejoint/>'
    link = '<geom type="capsule" fromto="0 0 0 .07 0 0" size=".028" mass=".15" contype="0" conaffinity="0"/>'
    xml += link
    for i in range(N):
        axis = "0 1 0" if i%2==0 else "0 0 1"
        xml += f'<body pos=".07 0 0"><joint name="j{i}" axis="{axis}" range="-90 90" armature=".001"/>'+link
    xml += '</body>'*(N+1)+'</worldbody><actuator>'
    xml += ''.join(f'<position joint="j{i}" kp="40" kv=".8" forcerange="-4 4"/>' for i in range(N))
    xml += '</actuator></mujoco>'
    (out/'snake.xml').write_text(xml)
    return mj.MjModel.from_xml_string(xml)

def track(m,x,q):
    data = mj.MjData(m)
    data.qpos[7:] = q[0]
    dt = m.opt.timestep
    errors,torque = [],[]
    for k in range(int(x[-1]/40/dt)):
        pos = k*dt*40/x[1]
        j = int(pos)
        goal = q[j]+(pos-j)*(q[j+1]-q[j])
        data.ctrl[:] = goal
        errors.append(data.qpos[7:]-goal)
        mj.mj_step(m,data)
        torque.append(abs(data.actuator_force).max())
    assert np.isfinite(errors).all() and data.time > x[-1]/40-.003
    return dict(rms_deg=float(np.degrees(np.sqrt(np.mean(np.square(errors))))),
                max_error_deg=float(np.degrees(np.max(np.abs(errors)))),peak_Nm=float(max(torque)))

def check():
    # Independent dense quadrature on a single winding.
    for i,v in enumerate(angles([small.wind],BODY,0),1):
        s = np.linspace(BODY-(i+1)*L,BODY-(i-1)*L,10001)
        f = -np.sin(s*small.tau) if i%2 else np.cos(s*small.tau)
        assert abs(v-small.wind[1]*np.trapezoid(f,s))<1e-8
    for t in [large,longpitch,small]:
        for lt in np.linspace(0,1,11):
            for mode in (3,4):
                p,d,r,vt,vh = control(t,small,lt,1-lt,mode)
                assert abs(lt*vt+(1-lt)*vh)<1e-10
                if mode==3:
                    assert abs(d-r-small.rot*(p+small.tau+d)+2*cos(small.alpha)/small.d)<1e-10
                else:
                    assert abs(vt)+abs(vh)<1e-10
    for case,expected in [('junction',100),('shear',100),('blockage',0)]:
        y = a = 0
        for length,k,_,twist in dodge(case):
            if k:
                y += (cos(a)-cos(a+length*k))/k
                a += length*k
            else:
                assert abs(abs(y)-48.5)<1e-8 and abs(a)<1e-8
            if twist==pi:
                # Reverse curvature in the original bending plane.
                a = -a
                y = -y
        assert abs(abs(y)-expected)<1e-8

if __name__ == '__main__':
    check()
    m = mechanism()
    report = {}
    for case in CASES:
        for mode in ([3,4] if case in ('diameter','fig9') else [3]):
            label = case+str(mode)
            x,q,c,start,stop = run(case,mode,.5)
            deg = np.degrees(q)
            r,j = np.unravel_index(np.argmax(abs(deg)),q.shape)
            result = dict(peak_deg=float(abs(deg[r,j])),joint=int(j+1),shift_mm=float(x[r]),
                          over90=int((abs(deg)>90).sum()),frames=len(x),entry=start,exit=stop)
            if case in ('blockage','diameter'):
                result.update(track(m,x,q))
            report[label] = result
            print(label,result,flush=True)
            header = 'shift_mm,time_s,psi0_rad,diff_rad,rot_tail_rad,slip_tail_mm,slip_head_mm,'
            header += ','.join('J%d_deg'%i for i in range(1,N+1))
            np.savetxt(out/(label+'.csv'),np.column_stack([x,x/40,c,deg]),delimiter=',',header=header,comments='',fmt='%.7f')
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print('PASS: quadrature, geometry, slip balance and finite trajectories')
