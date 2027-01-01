"""Fig. 10E/F. Units: mm and seconds outside MuJoCo."""
import sys,json
import numpy as np
import mujoco as mj
from rig40 import ET,src,build,start,geometry
from experiment import Log,OUT
from model import small,large,control
from rig40 import helix
ROOT=OUT.parent/'phase5'
from types import SimpleNamespace
def exterior():
    r=128.
    pitch=150.
    b=pitch/(2*np.pi)
    a=np.arctan2(b,r)
    tau=b/(r*r+b*b)
    gamma=np.arcsin(r/180.)
    line=(np.sqrt(180**2-r*r)-90*(1-np.sin(a)))/np.cos(a)
    guide=[(90*np.pi,1/90,0,gamma),(90*(np.pi/2-a),1/90,0,0),(line,0,0,-np.pi/2)]
    return SimpleNamespace(d=200,axis=37.8,rot=.0111,alpha=a,tau=tau,wind=(5000,r/(r*r+b*b),tau,0),guide=guide)
outer=exterior()
G=small.g+sum(j[0] for j in outer.guide)
def make():
    tree=ET.parse(src/'Snake_Robot_o40_pipe194.xml').getroot()
    for e in tree.findall('asset/mesh'):
        e.set('file',str((src/e.get('file')).resolve()))
    wall=tree.find(".//body[@name='hollow_cylinder']")
    wall.clear()
    wall.attrib.update(name='pipes',pos='0 0 .2')
    tree.find(".//geom[@name='floor']").set('pos','0 0 -3.2')
    n=32
    for j in range(n):
        a=2*np.pi*j/n
        ET.SubElement(wall,'geom',name=f'wall_{j}',type='box',
            size=f'2 .0015 {.100*np.tan(np.pi/n)+.00001}',
            pos=f'-2 {.0985*np.cos(a)} {.0985*np.sin(a)}',
            euler=f'{360*j/n} 0 0',rgba='.12 .64 .96 .09')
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

def paper(geo,u,psi,delta,offset):
    parts=[(4000,*small.wind[1:])]+small.guide+outer.guide+[outer.wind]
    s,left,right=geo
    center=u-s
    z=np.zeros(40,complex)
    start_s=-4000.
    phase=psi+small.tau*start_s
    for j,(length,k,tau,twist) in enumerate(parts):
        lo=np.clip(center-right-start_s,0,length)
        hi=np.clip(center+left-start_s,0,length)
        span=hi-lo
        z+=k*span*np.sinc(tau*span/(2*np.pi))*np.exp(1j*(phase+tau*(lo+hi)*.5))
        phase+=tau*length+twist
        if j==3: phase+=np.pi+offset+delta
        start_s+=length
    return np.where(np.arange(40)%2,-z.real,z.imag)


def rate(mode,v,lt,lh):
    t,h=small,outer
    if mode=='F':
        return control(t,h,lt,lh,4)[:2]*v
    # (30) and (40)-(43), opposite axial directions for the two windings
    A=(1-t.rot)/(1-h.rot)-1
    B=(-t.rot*t.tau+2*np.cos(t.alpha)/t.d+h.rot*h.tau-2*np.cos(h.alpha)/h.d)/(1-h.rot)
    den=t.axis*lt-h.axis*(1+A)*lh
    num=(t.axis*t.tau+np.sin(t.alpha))*lt-(h.axis*(h.tau+B)+np.sin(h.alpha))*lh
    p=np.clip(-v*num/(den if abs(den)>1e-9 else 1e-9),-.03,.03)
    return p,A*p+B*v

def follow(d,coord,base_x):
    # Fit the azimuth of the semicircle from joint positions, then solve
    # damped least squares for a change of the actual joint angles.
    n=np.searchsorted(-coord,60.)
    if n<3: return np.zeros(40)
    # Head tip and all joint anchors up to first anchored link
    P=d.xanchor[1:n+1]*1000-[0,0,200]
    s=coord[:n]-small.g
    phi=np.clip(s/90,0,np.pi)
    g=outer.guide
    q=np.clip((s-g[0][0])/90,0,g[1][0]/90)
    h=np.clip(s-g[0][0]-g[1][0],0,g[2][0])
    gamma=g[0][3]
    x=base_x+90*np.sin(phi)+np.minimum(s,0)-90*np.sin(q)-h*np.sin(outer.alpha)
    yz=90*(1-np.cos(phi))+(90*(1-np.cos(q))+h*np.cos(outer.alpha))*(-np.cos(gamma)+1j*np.sin(gamma))
    dist=(s-sum(p[0] for p in g)).clip(min=0)
    yz*=np.exp(1j*dist/np.hypot(128,150/(2*np.pi)))
    x-=dist*np.sin(outer.alpha)
    weight=1/(1+dist/420)
    theta=np.angle(np.sum((P[:,1]+1j*P[:,2])*yz.conjugate()*weight))
    yz*=np.exp(1j*theta)
    err=np.column_stack((x,yz.real,yz.imag))-P
    err=np.clip(err,-105,105)
    # For a tail-fixed chain, a positive joint rotation turns the upstream
    # links about the negative joint axis.
    J=np.cross(P[:,None,:]-P[None,:,:],d.xaxis[1:n+1][None,:,:])
    J*=np.triu(np.ones((n,n)),1)[:,:,None]
    J=J.transpose(0,2,1).reshape(-1,n)
    out=np.zeros(40)
    out[:n]=np.linalg.solve(J.T@J+np.eye(n)*130**2,J.T@err.ravel())
    return np.clip(out,-.32,.32)

def run(name,mode='F',speed=52,x0=-.155,offset=0.,brake=0.,mult=1.,gain=0.,phase=0.,approach=0.,ff=0.,hand=-1.,spin=1.,adjust=0.,bias=0.,elastic=0.,scale=1.,bound=0.,relax=1.,cut=10.,guard=0.,trim=0.,finish=0.,extra=0.):
    global outer
    outer=exterior()
    outer.tau*=hand
    outer.wind=(*outer.wind[:2],outer.tau,0)
    outer.axis*=spin
    m=make()
    log=Log(m,ROOT.resolve()/name)
    d,a,ph,rms=start(m,69,501,x0)
    geo=geometry(m)
    body=geo[0][-1]+137
    psi=u=delta=0.
    duration=(body+G+300)/speed+3+extra
    prev=d.ctrl.copy()
    reason='complete'
    for i in range(round(duration*50)+1):
        t=i*.02
        log.record(d,u,psi,delta)
        xyz=d.xpos[-41:]*1000
        x=xyz[:,0]
        rad=np.linalg.norm(xyz[:,1:]-[0,200],axis=1)
        inside=(x<0)&(rad<97)
        outside=(x<0)&(rad>100)
        if i%500==0:
            print(name,round(t),round(u),np.rint(x[[0,20,-1]]).astype(int),round(rad[0]),inside.sum(),outside.sum(),round(log.maxdepth,2),round(np.rad2deg(log.max_angle),2),flush=True)
        if log.maxdepth>cut or xyz[:,2].min()<-2900:
            reason='deep contact' if log.maxdepth>cut else 'drop'; break
        if not inside.any() and xyz[:,2].max()<-200:
            reason='drop';break
        if i==round(duration*50): break
        cmd=paper(geo,u,psi,delta,offset)
        cmd*=1+(scale-1+finish*np.clip((u-2600)/600,0,1))*np.clip((u-geo[0]-G+65)/130,0,1)
        vel=(cmd-prev)/.02
        prev=cmd.copy()
        if gain:
            cmd=cmd+gain*(cmd-d.qpos[7:])+ff*vel
        if elastic:
            cmd+=elastic*follow(d,u-geo[0],bias)
        if brake:
            qj=d.qpos[7:]
            cmd=np.clip(cmd,-np.pi/2,np.pi/2)-np.sign(qj)*np.clip((abs(qj)-1.2)*brake,0,.8)
        if bound:
            cmd=d.qpos[7:]+np.clip(cmd-d.qpos[7:],-bound,bound)
        if guard:
            qj=d.qpos[7:]
            # Suppress further flexion, then actively release a loaded joint.
            limit=np.clip(.48-guard*(abs(qj)-1.25),-.80,.75)
            cmd=np.where(np.sign(qj)*(cmd-qj)>limit,qj+np.sign(qj)*limit,cmd)
        log.advance(d,cmd,20)
        if t>=2.98:
            du=.02*speed
            mid=u+du/2
            dp,dd=rate('F' if mid<approach else mode,speed,max(body-mid,0),max(mid-G,0))
            psi+=.02*dp*mult
            delta+=.02*(dd+(adjust+trim*np.clip((u-920)/350,0,1))*(1+(relax-1)*np.clip((u-2660)/650,0,1))*speed/52.)
            u+=du
    return log.finish(dict(case=mode,speed=speed,x0=x0,offset=offset,brake=brake,mult=mult,gain=gain,phase=phase,approach=approach,adjust=adjust,bias=bias,elastic=elastic,scale=scale,bound=bound,relax=relax,cut=cut,guard=guard,trim=trim,finish=finish,extra=extra,ff=ff,hand=hand,spin=spin,reason=reason,time_s=t,fk_rms_mm=rms,outer=int(outside.sum()),inner=int(inside.sum())))
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],*map(float,sys.argv[3:]))
