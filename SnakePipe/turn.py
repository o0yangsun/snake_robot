"""Fig.10A: arc-length shift with rolling. Units: mm, seconds, radians."""
import sys
from experiment import *
from model import small
G=small.g
B=np.pi*50
END=2*G+B
def bend_angles(geo,u,psi,delta,offset,scale=1.):
    s,left,right=geo
    center=u-s
    z=np.zeros(40,complex)
    start=-4000.
    phase=psi+start*small.tau
    parts=[(4000,*small.wind[1:])]+small.guide+[(B,.01*scale,0,np.pi-delta)]+small.guide[::-1]+[small.wind]
    for j,(width,k,tau,twist) in enumerate(parts):
        l=np.clip(center-right-start,0,width)
        h=np.clip(center+left-start,0,width)
        w=h-l
        if tau:
            z+=k*w*np.sinc(tau*w/(2*np.pi))*np.exp(1j*(phase+tau*(h+l)*.5))
        else: z+=k*w*np.exp(1j*phase)
        start+=width
        phase+=tau*width+twist
        if j==3: phase+=offset+delta
    return np.where(np.arange(40)%2,-z.real,z.imag)

def run(name,speed=45.,axis=24.2,rot=.348,offset=0.,x=-.25,limit=3600,scale=1.,blend=0.,gain=0.,bias=0.,cruise=None,curve=None,lead=0.,width=180.,wave_scale=1.,error_cap=4.):
    if cruise is None: cruise=speed
    if curve is None: curve=scale
    m=junction()
    m.opt.enableflags |= mj.mjtEnableBit.mjENBL_NATIVECCD
    log=Log(m,name)
    d,a,ph,rms=start(m,69,501,x)
    geo=geometry(m)
    u=0.
    err=0.
    roll=0.
    ctrl=a*np.sin(ph)
    cleared=None
    reason='time limit'
    for k in range(int((3+(limit+1100)/min(speed,cruise))*100)+1):
        psi=roll-small.tau*u
        delta=-rot*roll+2*np.cos(small.alpha)*u/194
        mix=np.clip((u-410)/180,0,1)
        if k%2==0:
            ctrl=bend_angles(geo,u,psi,delta,offset,scale)
            if blend:
                dist=u-geo[0]-(G+B/2)
                ramp=np.clip((abs(dist)-90)/(180+(width-180)*mix),0,1)
                ramp=ramp*ramp*(3-2*ramp)
                axis_z=d.xaxis[1:,2]
                turn=-axis_z*(137/125)*np.exp(-.5*(dist/82)**2)*(scale+(curve-scale)*mix)
                wave=a*(1+(wave_scale-1)*mix)*np.sin(ph+roll+np.where(dist>0,offset+3.5+lead*mix,0))
                target=turn+wave*ramp
                ctrl=(1-blend)*ctrl+blend*target
                if u>410 and error_cap<3:
                    ctrl=d.qpos[7:]+np.clip(ctrl-d.qpos[7:],-error_cap,error_cap)
        if k%2==0: log.record(d,u,psi,delta+offset)
        if k%100==0:
            xh,yh,zh=d.xpos[log.root]*1000
            print(name,k//100,round(u),np.round(d.xpos[[log.root,log.root+20,-1],:2].ravel()*1000).astype(int),round(log.maxdepth,2),flush=True)
            if xh>180 and yh<110:
                reason='missed branch';break
            if log.maxdepth>15:
                reason='excess penetration';break
            if u>=limit:
                reason='shift limit';break
        if d.xpos[log.root:,1].min()>.15:
            if cleared is None: cleared=d.subtree_com[log.root,1]
            if d.subtree_com[log.root,1]-cleared>=.3:
                reason='cleared';break
        else: cleared=None
        log.advance(d,ctrl)
        if k>=299:
            step=(speed+mix*(cruise-speed))*.01
            if gain and u>400 and u<2870:
                pts=1000*d.xanchor[1:,:2]
                dist=u-G-B/2-geo[0]
                weights=np.exp(-.5*(dist/135)**2)
                e=(pts.sum(1)-1.15*dist)@weights/weights.sum()-bias
                err+=.025*(e-err)
                u+=step*np.clip(1+gain*err,.22,1.7)
            else: u+=step
            roll-=step*np.sin(small.alpha)/axis
    return log.finish(dict(speed=speed,axis=axis,rot=rot,offset=offset,initial_x=x,scale=scale,
            error_cap=error_cap,lead=lead,width=width,wave_scale=wave_scale,cruise=cruise,curve=curve,gain=gain,blend=blend,bias=bias,reason=reason,shift_mm=u,head_mm=(1000*d.xpos[log.root]).tolist(),tail_mm=(1000*d.xpos[-1]).tolist()))
if __name__=='__main__': run(sys.argv[1],*map(float,sys.argv[2:]))
