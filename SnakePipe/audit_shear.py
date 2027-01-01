"""Recheck all 41 STL convex hulls in saved poses, sampled every 20 ms."""
import sys,json
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull
from shear40 import make,ROOT,geometry,paper
from rig40 import helix

def verify():
    m=make(100)
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    assert m.nu==40 and abs(m.opt.timestep-.001)<1e-10
    for g in (50,75,100):
        gamma=np.arccos(1-g/360)
        assert abs(4*90*(1-np.cos(gamma))-g)<1e-8
        a,p,_=helix(m)
        assert np.allclose(paper(geometry(m),-100,.5,0,0,g),a*np.sin(p+.5))
    # Entrance and exit inner faces. Rays through the shared lens and the two rims.
    m.geom_group[-41:]=4
    group=np.array([1,0,0,0,0,0],dtype=np.uint8)
    hit=np.zeros(1,dtype=np.int32)
    def ray(pt,vec):
        return mj.mj_ray(m,d,np.array(pt,float),np.array(vec,float),group,1,-1,hit)
    for side in [-1,1]:
        for a in np.arange(32)*np.pi/16:
            assert abs(ray([side*.5,.1 if side>0 else 0,.2],[0,np.cos(a),np.sin(a)])-.097)<1e-6
    assert ray([-.3,.05,.2],[1,0,0])<0
    assert abs(ray([-.3,0,.2],[1,0,0])-.3)<1e-6
    assert abs(ray([.3,.1,.2],[-1,0,0])-.3)<1e-6
    print('PASS aperture, end rims, bore, winding window, offset, actuator checks')

def audit(name):
    folder=ROOT/name
    meta=json.loads((folder/'metrics.json').read_text())
    data=np.load(folder/'states.npz')
    t=data['t']
    q=data['qpos']
    a=np.loadtxt(folder/'trace.csv',delimiter=',',skiprows=1)
    assert np.isfinite(a).all() and np.allclose(a[:,59:99],q[:,7:],atol=1e-7)
    assert np.allclose(a[:,0],t) and np.max(abs(np.diff(t)-.02))<1e-6
    assert abs(np.percentile(data['depth'],95)-meta['p95_mm'])<1e-7
    m=make(meta['gap'])
    d=mj.MjData(m)
    gap=meta['gap']*.001
    # Convert the convex support points of each mesh to the parent body's frame once.
    cache={}
    verts=[]
    for i in range(m.ngeom-41,m.ngeom):
        j=m.geom_dataid[i]
        if j not in cache:
            mv=m.mesh_vert[m.mesh_vertadr[j]:m.mesh_vertadr[j]+m.mesh_vertnum[j]]
            cache[j]=mv[ConvexHull(mv).vertices]
        R=np.zeros(9)
        mj.mju_quat2Mat(R,m.geom_quat[i])
        verts.append(cache[j]@R.reshape(3,3).T+m.geom_pos[i])
    size=max(map(len,verts))
    pts=np.stack([np.pad(v,((0,size-len(v)),(0,0)),mode='edge') for v in verts])
    xmin=[]
    worst=-1.
    for pose in q:
        d.qpos[:]=pose
        mj.mj_kinematics(m,d)
        xyz=pts@d.xmat[-41:].reshape(-1,3,3).transpose(0,2,1)+d.xpos[-41:,None,:]
        x,y,z=xyz.transpose(2,0,1)
        xmin.append(x.min())
        # 3 mm axial tolerance at the sharp edge. Check penetration separately at 1 kHz.
        r2=(y-(x>0)*gap)**2+(z-.2)**2
        worst=max(worst,float(np.sqrt(r2[abs(x)>.003].max())))
    idx=np.flatnonzero(np.array(xmin)<=0)
    i=idx[-1]+1 if len(idx) else 0
    post=float(a[-1,1]-a[i,1]) if i<len(t) else 0.
    # Polygon circumradius 97.47 mm plus <3 mm allowable soft contact.
    inside=worst<=.1005
    crossed=post>=300 and inside and meta['reason']=='cleared'
    result=dict(exit_s=float(t[i]) if i<len(t) else None,post_mm=post,min_final_x_mm=1000*xmin[-1],
                max_vertex_radius_mm=worst*1000,inside=inside,crossed=crossed,accepted=crossed and meta['limits_ok'])
    (folder/'audit.json').write_text(json.dumps(result,indent=2))
    print(name,result,flush=True)
    return result
if __name__=='__main__':
    verify()
    for s in sys.argv[1:]: audit(s)
