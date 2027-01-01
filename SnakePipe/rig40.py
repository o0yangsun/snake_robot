"""Original MJCF robot in SI units. Distances in the curve controller are mm."""
from pathlib import Path
import numpy as np
import mujoco as mj
from snake40 import build, src, png
from model import Pipe, dodge
import xml.etree.ElementTree as ET

def geometry(m):
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    ids=np.array([m.joint('joint%d'%i).id for i in range(1,41)])
    axes=d.xaxis[ids]
    assert np.allclose(axes,np.tile([[0,1,0],[0,0,1]],(20,1)),atol=1e-6)
    assert np.array_equal(m.actuator_trnid[:,0],ids)
    links=1000*np.linalg.norm(np.diff(d.xanchor[ids],axis=0),axis=1)
    return np.r_[0,np.cumsum(links)],np.r_[137-links[0],links],np.r_[links,137-links[-1]]

def helix(m,r=69,p=501):
    s,left,right=geometry(m)
    b=p/(2*np.pi)
    h=np.hypot(r,b)
    tau=b/h**2
    amp=2*r/b*np.sin(tau*(left+right)/2)
    phase=tau*(-s+(left-right)/2)-np.arange(40)%2*np.pi/2
    return amp,phase,np.column_stack((-s*b/h,r*np.cos(s/h),-r*np.sin(s/h)))*.001

def align(m,d,theta,target):
    d.qpos[:7]=[0,0,0,1,0,0,0]
    d.qpos[7:]=theta
    mj.mj_forward(m,d)
    P=d.xanchor[1:].copy()
    U,_,V=np.linalg.svd((P-P.mean(0)).T@(target-target.mean(0)))
    rot=V.T@np.diag([1.,1.,np.linalg.det(V.T@U.T)])@U.T
    d.qpos[:3]=target.mean(0)-rot@P.mean(0)
    mj.mju_mat2Quat(d.qpos[3:7],rot.ravel())
    d.ctrl[:]=theta
    mj.mj_forward(m,d)
    return np.sqrt(np.mean(np.sum((d.xanchor[1:]-target)**2,axis=1)))*1000

def start(m,r,p,x,scale=1):
    a,ph,Q=helix(m,r,p)
    d=mj.MjData(m)
    rms=align(m,d,a*np.sin(ph),Q+[x,0,.2])
    # Start slightly unwound to avoid forcing the STL surfaces into the wall.
    if scale!=1:
        scaled=Q.copy()
        scaled[:,0]/=(1-.32*(1-scale))
        align(m,d,scale*a*np.sin(ph),scaled+[x,0,.2])
    return d,a,ph,rms

def wall_depth(d,root):
    c=d.contact
    if not len(c): return 0.
    return max(0.,-1000*np.min(c.dist[np.min(c.geom,axis=1)<root],initial=0.))


def junction():
    """Polygonal T made from the boundary of two intersecting open bores."""
    root=ET.parse(src/'Snake_Robot_o40_pipe194.xml').getroot()
    asset=root.find('asset')
    for e in asset.findall('mesh'):
        e.set('file',str((src/e.get('file')).resolve()))
    wall=root.find(".//body[@name='hollow_cylinder']")
    wall.clear()
    wall.attrib.update(name='junction',pos='0 0 .2')
    def panel(corners,n):
        a=np.array(corners)
        center=a.mean(0)
        v=np.vstack([a-center,a-center+.008*np.array(n)])
        name='wall%d'%len(wall)
        fmt=lambda arr:' '.join('%.9f'%x for x in arr.ravel())
        ET.SubElement(asset,'mesh',name=name,vertex=fmt(v))
        ET.SubElement(wall,'geom',type='mesh',mesh=name,pos=fmt(center),name=name,rgba='.16 .53 .83 .065')
    # y(z) equals |x(z)| on both seams. End every inner face at this intersection.
    count=32
    R=.097/np.cos(np.pi/count)
    for i in range(count):
        a=(i-count/4)*2*np.pi/count
        b=a+2*np.pi/count
        y,z=R*np.cos(a),R*np.sin(a)
        Y,Z=R*np.cos(b),R*np.sin(b)
        c,s=np.cos((a+b)/2),np.sin((a+b)/2)
        if c<0:
            panel([[-4,y,z],[4,y,z],[4,Y,Z],[-4,Y,Z]],[0,c,s])
        else:
            for sign in [-1,1]:
                panel([[sign*y,y,z],[sign*4,y,z],[sign*4,Y,Z],[sign*Y,Y,Z]],[0,c,s])
                panel([[sign*y,y,z],[sign*y,4,z],[sign*Y,4,Z],[sign*Y,Y,Z]],[sign*c,0,s])
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    base=build()
    for prop in ('actuator_gainprm','actuator_biasprm','actuator_forcerange','dof_damping','dof_armature',
                 'jnt_axis','jnt_range','body_mass','body_inertia','body_pos','body_quat','geom_friction'):
        A,B=getattr(m,prop),getattr(base,prop)
        if prop.startswith('body_') or prop.startswith('geom_'): A,B=A[-41:],B[-41:]
        assert np.allclose(A,B),prop
    m.vis.global_.offwidth=1800
    m.vis.global_.offheight=1080
    m.vis.map.znear=.0005
    m.vis.quality.offsamples=2
    m.geom_group[m.geom('floor').id]=5
    m.geom_rgba[-41:]=base.geom_rgba[-41:]
    return m
