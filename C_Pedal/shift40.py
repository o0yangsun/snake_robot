"""Fig. 11: head-side straight extension, virtual hoop at (0,0,H).
Only geometric and 40-axis FK verification. No environment constraints yet.
"""
from cpedal40 import *
import json

def state(k,phase,q):
    if not (0<=q<=1 and phase in ('A','B') and k>=0):
        raise ValueError((k,phase,q))
    if phase=='A':
        # Eq. 17 with a final 5% blend to zero, eliminating the 10 mm jump.
        a=(1-q)*A+q*.010
        z=max(0,(q-.95)/.05)
        a*=max(0,1-z*z*(3-2*z))
        b=2*np.arctan2(2*a,D)
        length=D/np.sinc(b/np.pi)
        span=D
        passed=k*(L-D)+L-length
    else:
        b=0.
        length=span=(1-q)*D
        passed=(k+1)*(L-D)
    return passed,length,span,b

def shape(s,k,phase,q):
    passed,length,span,b=state(k,phase,q)
    u=s-passed
    p=np.column_stack((-u,np.zeros_like(u),np.full_like(u,H)))
    angles=np.zeros((2,len(s)))
    tail=u>=length
    t=u[tail]-length+(k+1)*L
    p[tail]=curve(t)
    p[tail,0]+=(k+1)*D-span
    angles[:,tail]=integral(t)
    v=(u>=0)&~tail
    if b>1e-8:
        r=length/(4*b)
        t=u[v]/r
        mid=(t>=b)&(t<3*b)
        theta=np.where(t<b,t,np.where(mid,2*b-t,t-4*b))
        x=np.where(t<b,0,np.where(mid,D/2,D))+np.where(mid,-1,1)*r*np.sin(theta)
        y=2*r*np.sin(theta/2)**2
        y=np.where(mid,4*r*np.sin(b/2)**2-y,y)
        direction=np.array([(-1)**k*W/(2*A),-H/A])
        p[v,0]=-x
        p[v,1:]+=y[:,None]*direction
        angles[:,v]=direction[::-1,None]*np.array([[1],[-1]])*theta
    return p,angles

def test():
    m,s=load_model()
    d=mj.MjData(m)
    h=s[2]/2
    grid=np.linspace(-.1,3.,1500)
    assert np.allclose(shape(grid[grid>=0],0,'A',0)[0],curve(grid[grid>=0]))
    rows=[]
    for k in range(2):
        for left,right in [((k,'A',1),(k,'B',0)),((k,'B',1),(k+1,'A',0))]:
            for a,b in zip(shape(grid,*left),shape(grid,*right)):
                assert np.allclose(a,b,atol=1e-9)
        for phase in 'AB':
            for q in np.linspace(0,1,101):
                args=k,phase,q
                lt,length,span,b=state(*args)
                ends=shape(np.array([lt,lt+length]),*args)[0]
                assert np.allclose(ends,[[0,0,H],[-span,0,H]],atol=1e-8)
                target=shape(s,*args)[0]
                diff=shape(s+h,*args)[1]-shape(s-h,*args)[1]
                seed_q=diff[np.arange(40)%2,np.arange(40)]
                rot,joints=fit_target(m,d,target,seed_q)
                p=set_pose(m,d,rot,joints)
                e=np.linalg.norm(center(p)-center(target),axis=1)
                rows.append([k,int(phase=='B'),q,lt,length,span,*joints,np.mean(e**2)])
    rows=np.array(rows)
    assert np.isfinite(rows).all()
    joint=np.degrees(rows[:,6:46])
    stats=dict(samples=len(rows),feed_per_cycle_mm=1000*(L-D),
               rms_mm=1000*np.sqrt(rows[:,-1].mean()),max_abs_angle_deg=np.max(abs(joint)),
               max_step_deg=np.max(abs(np.diff(joint,axis=0))),
               switch_jump_deg=np.max(abs(np.diff(joint,axis=0)[[100,201,302]])))
    assert stats['switch_jump_deg']<1e-4 and stats['max_abs_angle_deg']<90
    out=Path(__file__).parent/'results'
    out.mkdir(exist_ok=True)
    np.savetxt(out/'shift.csv',rows,delimiter=',',header='k,is_B,q,passed_m,length_m,span_m,'+
               ','.join('q%d_rad'%i for i in range(1,41))+',mse_m2',comments='')
    (out/'shift.json').write_text(json.dumps(stats,indent=2))
    print(stats)

if __name__=='__main__':
    test()
