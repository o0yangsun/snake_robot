"""Recheck all 41 STL convex hulls in saved poses, sampled every 20 ms."""
import sys,json
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull
from diameter40 import make,ROOT,geometry,paper
from rig40 import helix

def verify():
    m=make()
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    assert m.nu==40 and abs(m.opt.timestep-.001)<1e-10
    a,p,_=helix(m,117,556)
    assert np.allclose(paper(geometry(m),-100,.5,0,0),a*np.sin(p+.5))
    m.geom_group[-41:]=4
    group=np.array([1,0,0,0,0,0],dtype=np.uint8)
    hit=np.zeros(1,dtype=np.int32)
    def ray(pt,vec):
        return mj.mj_ray(m,d,np.array(pt,float),np.array(vec,float),group,1,-1,hit)
    for side in [-1,1]:
        for a in np.arange(32)*np.pi/16:
            assert abs(ray([side*.5,0,.2],[0,np.cos(a),np.sin(a)])-(.145 if side<0 else .097))<1e-6
    for a in np.arange(64)*np.pi/32:
        v=np.array([0,np.cos(a),np.sin(a)])
        assert ray(np.array([-.3,0,.2])+.096*v,[1,0,0])<0
        for r in (.098,.104,.106,.125,.144):
            assert abs(ray(np.array([-.3,0,.2])+r*v,[1,0,0])-.3)<1e-6
    print('PASS 290/194 mm concentric bores, annular shoulder, winding, actuators')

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
    seen=set()
    history=[]
    for pose in q:
        d.qpos[:]=pose
        mj.mj_kinematics(m,d)
        xyz=pts@d.xmat[-41:].reshape(-1,3,3).transpose(0,2,1)+d.xpos[-41:,None,:]
        x,y,z=xyz.transpose(2,0,1)
        xmin.append(x.min())
        r2=y*y+(z-.2)**2
        # Record the interface section, and enforce the downstream bore at X >= 3 mm.
        big=r2[x<0].max(initial=0.)
        sm=r2[x>=.003].max(initial=0.)
        rim=0.
        for j in np.flatnonzero((x.min(1)<=.003)&(x.max(1)>=0)):
            l,r=edges[j]
            for plane in (0.,.003):
                u=x[j,l]-plane
                v=x[j,r]-plane
                keep=(u*v<=0)&(u!=v)
                if not keep.any(): continue
                f=u[keep]/(u[keep]-v[keep])
                yz=xyz[j,l[keep],1:]*(1-f[:,None])+xyz[j,r[keep],1:]*f[:,None]-[0,.2]
                peak=(yz**2).sum(1).max()
                if plane==0:
                    seen.add(j)
                    rim=max(rim,peak)
                else: sm=max(sm,peak)
        history.append(np.sqrt([big,sm,rim])*1000)
    hist=np.asarray(history)
    rb,rs,rr=hist.max(0)
    np.savetxt(folder/'radii.csv',np.column_stack((t,hist)),delimiter=',',header='time_s,large_mm,small_mm,rim_mm',comments='',fmt='%.7f')
    idx=np.flatnonzero(np.array(xmin)<=0)
    i=idx[-1]+1 if len(idx) else 0
    post=float(a[-1,1]-a[i,1]) if i<len(t) else 0.
    # Polygon circumradius 97.47 mm plus <3 mm allowable soft contact.
    inside=bool(rb<=148.75 and rs<=100.5)
    crossed=post>=300 and inside and len(seen)==41 and meta['reason']=='cleared'
    result=dict(links_at_rim=len(seen),max_large_mm=rb,max_small_mm=rs,max_rim_mm=rr,
                exit_s=float(t[i]) if i<len(t) else None,post_mm=post,min_final_x_mm=1000*xmin[-1],
                inside=inside,crossed=crossed,accepted=crossed and meta['limits_ok'])
    (folder/'audit.json').write_text(json.dumps(result,indent=2))
    print(name,result,flush=True)
    return result
if __name__=='__main__':
    verify()
    for s in sys.argv[1:]: audit(s)
