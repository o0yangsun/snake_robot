"""Fig. 10B. Units: mm and seconds outside MuJoCo."""
import sys,json
import numpy as np
import mujoco as mj
from rig40 import ET,src,build,start,geometry
from experiment import Log,OUT
from model import small
ROOT=OUT.parent/'phase2'
G=small.g
def make(gap):
    tree=ET.parse(src/'Snake_Robot_o40_pipe194.xml').getroot()
    for e in tree.findall('asset/mesh'):
        e.set('file',str((src/e.get('file')).resolve()))
    wall=tree.find(".//body[@name='hollow_cylinder']")
    wall.clear()
    wall.attrib.update(name='pipes',pos='0 0 .2')
    n=32
    for side in (-1,1):
        for j in range(n):
            a=2*np.pi*j/n
            y=.101*np.cos(a)+(gap*.001 if side==1 else 0)
            z=.101*np.sin(a)
            ET.SubElement(wall,'geom',name=f'wall_{side}_{j}',type='box',
                size=f'2 .004 {.097*np.tan(np.pi/n)+.00002}',pos=f'{2*side} {y} {z}',
                euler=f'{360*j/n} 0 0',rgba='.15 .6 .87 .075' if side<0 else '.16 .81 .68 .07')
    m=mj.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'))
    m.opt.enableflags |= mj.mjtEnableBit.mjENBL_NATIVECCD
    base=build()
    for k in ('actuator_gainprm','actuator_biasprm','actuator_forcerange','dof_damping','dof_armature',
              'jnt_axis','jnt_range','body_mass','body_inertia','body_pos','body_quat','geom_friction','geom_condim'):
        a,b=getattr(m,k),getattr(base,k)
        if k.startswith(('geom','body')): a,b=a[-41:],b[-41:]
        assert np.allclose(a,b),k
    m.vis.global_.offwidth=1600
    m.vis.global_.offheight=900
    m.vis.map.znear=.0005
    m.vis.quality.offsamples=2
    m.geom_group[m.geom('floor').id]=5
    m.geom_rgba[-41:]=base.geom_rgba[-41:]
    return m

def paper(geo,u,roll,delta,offset,gap):
    gamma=np.arccos(1-gap/360)
    arc=(90*gamma,1/90,0,np.pi)
    parts=[(4000,*small.wind[1:])]+small.guide+[arc]*3+[(*arc[:3],np.pi-delta)]+small.guide[::-1]+[(5000,*small.wind[1:])]
    s,left,right=geo
    center=u-s
    z=np.zeros(40,complex)
    start_s=-4000.
    phase=roll+small.tau*(start_s-u)
    for j,(length,k,tau,twist) in enumerate(parts):
        lo=np.clip(center-right-start_s,0,length)
        hi=np.clip(center+left-start_s,0,length)
        span=hi-lo
        z+=k*span*np.sinc(tau*span/(2*np.pi))*np.exp(1j*(phase+tau*(lo+hi)*.5))
        phase+=tau*length+twist
        if j==3: phase+=offset+delta
        start_s+=length
    return np.where(np.arange(40)%2,-z.real,z.imag)

def run(name,gap=100,w=1.1,width=110,scale=1.,lead=0.,cap=.26,fade=230,mode='feedback',duration=180,offset=0.,x0=-.285,steer=0.,brake=0.):
    m=make(gap)
    log=Log(m,ROOT.resolve()/name)
    d,a,ph,rms=start(m,69,501,x0)
    geo=geometry(m)
    roll=0.
    u=0.
    reason='timeout'
    best=-1000
    stop=0
    clear=None
    for i in range(round(duration*50)+1):
        t=i*.02
        delta=-.348*roll+2*np.cos(small.alpha)*u/194
        log.record(d,u,roll-small.tau*u,delta+offset)
        P=d.xanchor[1:]*1000
        x=P[:,0]
        if i%250==0:
            print(name,round(t),np.rint(d.xpos[[log.root,log.root+20,-1],:2].ravel()*1000).astype(int),round(log.maxdepth,3),flush=True)
        if log.maxdepth>8 or np.max(abs(P[:,2]-200))>125:
            reason='excess penetration';break
        if x.max()>3600:
            reason='pipe end';break
        if d.xpos[log.root:,0].min()>.10:
            if clear is None: clear=d.subtree_com[log.root,0]
            if d.subtree_com[log.root,0]-clear>=.31:
                reason='cleared';break
        else: clear=None
        if x[0]>best+20: best=x[0];stop=t
        if t-stop>24:
            reason='stalled';break
        if mode=='paper':
            ctrl=paper(geo,u,roll,delta,offset,gap)
        else:
            # Anchor feedback locks a smooth S-shaped transition to the two open rims.
            q=np.clip((abs(x)-70)/fade,0,1)
            ramp=q*q*(3-2*q)
            v=np.tanh(x/width)
            slope=gap*.5/width*(1-v*v)
            curvature=-gap/(width*width)*v*(1-v*v)/(1+slope*slope)**1.5
            arc=-137*curvature*d.xaxis[1:,2]*scale
            wave=a*np.sin(ph+roll+lead*(x>0))
            target=arc+ramp*wave
            if steer and x[0]<220:
                tip=d.xmat[log.root].reshape(3,3)[:,2]*30+P[0]
                goal=np.array([gap*.5*(1+np.tanh((tip[0]+40)/95)),200])
                err=goal-tip[1:]
                weights=np.maximum(0,1-np.arange(40)/4)*np.clip((220-x[0])/90,0,1)
                target+=steer*weights*(d.xaxis[1:,1]*err[1]-d.xaxis[1:,2]*err[0])
            ctrl=d.qpos[7:]+np.clip(target-d.qpos[7:],-cap,cap)
            if brake:
                # Use available servo travel to unload a joint approaching its soft stop.
                qj=d.qpos[7:]
                ctrl-=np.sign(qj)*np.clip((abs(qj)-1.16)*brake,0,.68)
        if i==round(duration*50): break
        log.advance(d,ctrl,20)
        if t>=2.98:
            roll-=.02*w
            u+=.02*w*24.2/np.sin(small.alpha)
    return log.finish(dict(case='shear',gap=gap,w=w,width=width,scale=scale,lead=lead,cap=cap,fade=fade,mode=mode,
            duration=duration,offset=offset,x0=x0,steer=steer,brake=brake,reason=reason,time_s=t,fk_rms_mm=rms,head_x=float(x[0]),tail_x=float(d.xpos[-1,0]*1000)))
if __name__=='__main__':
    name=sys.argv[1]
    args=[float(k) if k not in ('feedback','paper') else k for k in sys.argv[2:]]
    run(name,*args)
