"""Fig. 10D. Units: mm and seconds outside MuJoCo."""
import sys,json
import numpy as np
import mujoco as mj
from rig40 import ET,src,build,start,geometry
from experiment import Log,OUT
from model import small,large,control
from rig40 import helix
ROOT=OUT.parent/'phase4'
G=large.g+small.g
def make():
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
            r=.145 if side<0 else .097
            def tile(name,x,l,inner,outer,color):
                mid=(inner+outer)/2
                ET.SubElement(wall,'geom',name=name,type='box',
                    size=f'{l} {(outer-inner)/2} {inner*np.tan(np.pi/n)+.00002}',
                    pos=f'{x} {mid*np.cos(a)} {mid*np.sin(a)}',
                    euler=f'{360*j/n} 0 0',rgba=color)
            tile(f'wall_{side}_{j}',(-2 if side<0 else 2.004),(2 if side<0 else 1.996),r,r+.008,'.12 .57 .96 .085' if side<0 else '.12 .89 .68 .085')
            if side>0:
                # Fill the shoulder from small bore to the large bore.
                mid=.123
                ET.SubElement(wall,'geom',name=f'step_{j}',type='box',
                    size=f'.004 .026 {.149*np.tan(np.pi/n)+.00002}',
                    pos=f'.004 {mid*np.cos(a)} {mid*np.sin(a)}',
                    euler=f'{360*j/n} 0 0',rgba='1 .55 .12 .52')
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

def paper(geo,u,roll,delta,offset):
    parts=[(4000,*large.wind[1:])]+large.guide+small.guide[::-1]+[(5000,*small.wind[1:])]
    s,left,right=geo
    center=u-s
    z=np.zeros(40,complex)
    start_s=-4000.
    phase=roll+large.tau*(start_s-u)
    for j,(length,k,tau,twist) in enumerate(parts):
        lo=np.clip(center-right-start_s,0,length)
        hi=np.clip(center+left-start_s,0,length)
        span=hi-lo
        z+=k*span*np.sinc(tau*span/(2*np.pi))*np.exp(1j*(phase+tau*(lo+hi)*.5))
        phase+=tau*length+twist
        if j==3: phase+=np.pi+offset+delta
        start_s+=length
    return np.where(np.arange(40)%2,-z.real,z.imag)

def run(name,w=1.5,lead=0.,width=220,flat=50,steer=.006,amp=1.,mode='feedback',speed=42.,x0=-.26,cap=.26,ratio=1.,lift=0.,reach=4.,center=0.,limit=90.,brake=0.):
    m=make()
    log=Log(m,ROOT.resolve()/name)
    d,a,ph,rms=start(m,117,556,x0)
    b,bh,_=helix(m,69,501)
    geo=geometry(m)
    body=geo[0][-1]+137
    duration=155
    psi=u=delta=0.
    best=-1000
    stop=0
    clear=None
    reason='timeout'
    for i in range(round(duration*50)+1):
        t=i*.02
        log.record(d,u,psi,delta)
        P=d.xanchor[1:]*1000
        x=P[:,0]
        if i%500==0:
            print(name,round(t),np.rint(d.xpos[[log.root,log.root+20,-1],0]*1000).astype(int),round(log.maxdepth,3),flush=True)
        if log.maxdepth>8 or np.max(abs(P[:,2]-200))>168:
            reason='excess penetration';break
        if x.max()>3600:
            reason='pipe end';break
        if d.xpos[log.root:,0].min()>.10:
            if clear is None: clear=d.subtree_com[log.root,0]
            if d.subtree_com[log.root,0]-clear>=.31:
                reason='cleared';break
        else: clear=None
        if x[0]>best+20: best=x[0];stop=t
        if t-stop>28:
            reason='stalled';break
        if mode=='paper':
            ctrl=paper(geo,u,psi+large.tau*u,delta,lead)
            ctrl=np.clip(ctrl,-np.deg2rad(limit),np.deg2rad(limit))
            if brake:
                # Reduce the reference of joints nearing their soft stops.
                qj=d.qpos[7:]
                ctrl-=np.sign(qj)*np.clip((abs(qj)-1.20)*brake,0,.8)
        else:
            q=np.clip((abs(x)-flat)/width,0,1)
            ramp=q*q*(3-2*q)
            target=ramp*np.where(x<=0,amp*a*np.sin(ph+psi),b*np.sin(bh+psi*ratio+lead))
            if steer and x[0]<210:
                tip=d.xmat[log.root].reshape(3,3)[:,2]*30+P[0]
                err=np.array([0.,200+lift])-tip[1:]
                weights=np.maximum(0,1-np.arange(40)/reach)*np.clip((210-x[0])/115,0,1)
                target+=steer*weights*(d.xaxis[1:,1]*err[1]-d.xaxis[1:,2]*err[0])
            target+=center*np.exp(-.5*(x/95)**2)*(d.xaxis[1:,1]*(200-P[:,2])+d.xaxis[1:,2]*P[:,1])
            ctrl=d.qpos[7:]+np.clip(target-d.qpos[7:],-cap,cap)
        if i==round(duration*50): break
        log.advance(d,ctrl,20)
        if t>=2.98:
            if mode=='paper':
                du=.02*speed
                v=u+du/2
                rates=control(large,small,max(body-v,0),max(v-G,0),3)
                psi+=du*rates[0]
                delta+=du*rates[1]
                u+=du
            else:
                psi-=.02*w
    return log.finish(dict(case='diameter',w=w,lead=lead,width=width,flat=flat,steer=steer,amp=amp,mode=mode,speed=speed,x0=x0,cap=cap,ratio=ratio,lift=lift,reach=reach,center=center,limit=limit,brake=brake,reason=reason,time_s=t,fk_rms_mm=rms,head_x=float(x[0]),tail_x=float(d.xpos[-1,0]*1000)))
if __name__=='__main__':
    run(sys.argv[1],*[k if k in ('feedback','paper') else float(k) for k in sys.argv[2:]])
