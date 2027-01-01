"""Recheck all 41 STL convex hulls in saved poses, sampled every 20 ms."""
import sys,json
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull
from block40 import make,ROOT,geometry,paper
from rig40 import helix

def verify():
    m=make()
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    assert m.nu==40 and abs(m.opt.timestep-.001)<1e-10
    a,p,_=helix(m)
    assert np.allclose(paper(geometry(m),-100,.5,0,0),a*np.sin(p+.5))
    m.geom_group[-41:]=4
    group=np.array([1,0,0,0,0,0],dtype=np.uint8)
    hit=np.zeros(1,dtype=np.int32)
    def ray(pt,vec):
        return mj.mj_ray(m,d,np.array(pt,float),np.array(vec,float),group,1,-1,hit)
    for side in [-1,1]:
        for a in np.arange(32)*np.pi/16:
            assert abs(ray([side*.5,0,.2],[0,np.cos(a),np.sin(a)])-.097)<1e-6
    assert ray([-.3,.05,.2],[1,0,0])<0
    for side in (-1,1):
        assert abs(ray([side*.3,-.05,.2],[-side,0,0])-.295)<1e-6
    assert abs(ray([0,.05,.2],[0,-1,0])-.05)<1e-6
    print('PASS 194 mm bore, 10 mm plate, half aperture, winding, actuator checks')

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
    m=make()
    d=mj.MjData(m)
    edges=[]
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
        faces=ConvexHull(cache[j]).simplices
        edges.append(np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[0,2]]]),axis=1),axis=0).T)
        verts.append(cache[j]@R.reshape(3,3).T+m.geom_pos[i])
    size=max(map(len,verts))
    pts=np.stack([np.pad(v,((0,size-len(v)),(0,0)),mode='edge') for v in verts])
    xmin=[]
    worst=-1.
    margin=np.inf
    seen=set()
    history=[]
    for pose in q:
        local=np.inf
        d.qpos[:]=pose
        mj.mj_kinematics(m,d)
        xyz=pts@d.xmat[-41:].reshape(-1,3,3).transpose(0,2,1)+d.xpos[-41:,None,:]
        x,y,z=xyz.transpose(2,0,1)
        xmin.append(x.min())
        worst=max(worst,float(np.sqrt((y*y+(z-.2)**2).max())))
        # Minimum Y of every convex hull clipped to the physical plate's X slab.
        for j in np.flatnonzero((x.min(1)<=.005)&(x.max(1)>=-.005)):
            seen.add(j)
            local=min(local,y[j,abs(x[j])<=.005].min(initial=np.inf))
            l,r=edges[j]
            for face in (-.005,.005):
                u=x[j,l]-face
                v=x[j,r]-face
                keep=u*v<0
                f=u[keep]/(u[keep]-v[keep])
                local=min(local,((1-f)*y[j,l[keep]]+f*y[j,r[keep]]).min(initial=np.inf))
        margin=min(margin,local)
        history.append(local*1000 if np.isfinite(local) else np.nan)
    np.savetxt(folder/'edge.csv',np.column_stack((t,history)),delimiter=',',header='time_s,min_y_in_slab_mm',comments='',fmt='%.7f')
    idx=np.flatnonzero(np.array(xmin)<=.005)
    i=idx[-1]+1 if len(idx) else 0
    post=float(a[-1,1]-a[i,1]) if i<len(t) else 0.
    # Polygon circumradius 97.47 mm plus <3 mm allowable soft contact.
    inside=worst<=.1005 and bool(margin>=-.003) and len(seen)==41
    crossed=post>=300 and inside and meta['reason']=='cleared'
    result=dict(closest_s=float(t[np.nanargmin(history)]) if seen else None,links_at_plate=len(seen),min_clearance_mm=float(margin*1000) if np.isfinite(margin) else None,exit_s=float(t[i]) if i<len(t) else None,post_mm=post,min_final_x_mm=1000*xmin[-1],
                max_vertex_radius_mm=worst*1000,inside=inside,crossed=crossed,accepted=crossed and meta['limits_ok'])
    (folder/'audit.json').write_text(json.dumps(result,indent=2))
    print(name,result,flush=True)
    return result
if __name__=='__main__':
    verify()
    for s in sys.argv[1:]: audit(s)
