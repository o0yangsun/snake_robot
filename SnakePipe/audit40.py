"""Verify model, Eq. 3 and crossing independently of the stopping condition."""
from experiment import *
from turn import bend_angles
from rig40 import helix
from scipy.spatial import ConvexHull
import sys

def tests():
    m=junction()
    geo=geometry(m)
    a,p,_=helix(m)
    for psi in [-1.2,0,1.8]:
        # Keep even the head integration window on the entrance winding.
        assert np.allclose(bend_angles(geo,-100,psi,0,0),a*np.sin(p+psi-100*501/(2*np.pi)/(69**2+(501/(2*np.pi))**2)))
    # Move a ray from centreline to the wall in all 32 face normals (rays along shared edges are ambiguous).
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    group=np.zeros(6,dtype=np.uint8)
    group[0]=1
    # Ignore dynamic bodies with a separate visual group in this disposable model.
    m.geom_group[-41:]=4
    hit=np.zeros(1,dtype=np.int32)
    def ray(pt,v):
        return mj.mj_ray(m,d,np.array(pt,dtype=float),np.array(v,dtype=float),group,1,-1,hit)
    assert ray([0,0,.2],[0,1,0])<0
    assert ray([-.5,0,.2],[1,0,0])<0
    for ang in (np.arange(32)+.5)*np.pi/16:
        for pt,v in [([-.5,0,.2],[0,np.cos(ang),np.sin(ang)]),([0,.5,.2],[np.cos(ang),0,np.sin(ang)])]:
            assert abs(ray(pt,v)-.097)<.001
    print('PASS: robot properties, joint axes, winding integral and T aperture')

def audit(name):
    path=OUT/name
    a=np.loadtxt(path/'trace.csv',delimiter=',',skiprows=1)
    data=np.load(path/'states.npz')
    meta=json.loads((path/'metrics.json').read_text())
    assert np.isfinite(a).all() and np.allclose(data['t'],a[:,0])
    assert np.allclose(data['qpos'][:,7:],a[:,59:99],atol=1e-7)
    assert abs(np.percentile(data['depth'],95)-meta['p95_mm'])<1e-7
    m=junction()
    m.opt.enableflags |= mj.mjtEnableBit.mjENBL_NATIVECCD
    d=mj.MjData(m)
    hull={}
    geoms=np.arange(m.ngeom-41,m.ngeom)
    for j in np.unique(m.geom_dataid[geoms]):
        v=m.mesh_vert[m.mesh_vertadr[j]:m.mesh_vertadr[j]+m.mesh_vertnum[j]]
        hull[j]=v[ConvexHull(v).vertices].astype(float)
    def min_y(q):
        d.qpos[:]=q
        mj.mj_fwdPosition(m,d)
        return min((hull[m.geom_dataid[i]]@d.geom_xmat[i,3:6]).min()+d.geom_xpos[i,1] for i in geoms)
    # Require the whole mesh beyond y=97 mm continuously through the last 300 mm.
    start=len(a)
    if a[-1,11]>90:
        for k in range(len(a)-1,-1,-1):
            if min_y(data['qpos'][k])<=.097: break
            start=k
    post=float(a[-1,2]-a[start,2]) if start<len(a) else 0.
    results=dict(mesh_exit_s=float(a[start,0]) if start<len(a) else None,
                 post_exit_mm=post,final_min_y_mm=1000*float(min_y(data['qpos'][-1])),
                 crossed=post>=300,accepted=bool(post>=300 and meta['limits_ok']))
    print(name,results)
    (path/'audit.json').write_text(json.dumps(results,indent=2))
    return results

if __name__=='__main__':
    tests()
    for key in sys.argv[1:]: audit(key)
