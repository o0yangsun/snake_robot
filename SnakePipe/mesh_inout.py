"""Additional check using mesh COMs instead of link frame origins.
Tests for sidewall crossings based on the physical mesh centres and samples vertex radii.
"""
from inout40 import *
from scipy.spatial import ConvexHull
def check(name):
    folder=ROOT/name
    data=np.load(folder/'states.npz')
    m=make()
    d=mj.MjData(m)
    vs=[]
    cache={}
    for i in range(m.ngeom-41,m.ngeom):
        j=m.geom_dataid[i]
        if j not in cache:
            v=m.mesh_vert[m.mesh_vertadr[j]:m.mesh_vertadr[j]+m.mesh_vertnum[j]]
            cache[j]=v[ConvexHull(v).vertices]
        R=np.zeros(9)
        mj.mju_quat2Mat(R,m.geom_quat[i])
        vs.append(cache[j]@R.reshape(3,3).T+m.geom_pos[i])
    n=max(map(len,vs))
    verts=np.stack([np.pad(v,((0,n-len(v)),(0,0)),mode='edge') for v in vs])
    seen=np.zeros(41,dtype=bool)
    valid=True
    peak_in=0.
    low_out=1.
    for q in data['qpos']:
        d.qpos[:]=q
        mj.mj_kinematics(m,d)
        mat=d.xmat[-41:].reshape(-1,3,3).transpose(0,2,1)
        pos=d.xpos[-41:]-[0,0,.2]
        com=(m.geom_pos[-41:,None,:]@mat)[:,0,:]+pos
        seen|=com[:,0]>0
        inside=np.hypot(com[:,1],com[:,2])<.0985
        if np.any((~inside)&(~seen)&(com[:,0]<-.003)):valid=False
        xyz=verts@mat+pos[:,None,:]
        x,y,z=xyz.transpose(2,0,1)
        r2=y*y+z*z
        back=(x<-.003)&(com[:,0,None]<-.003)
        peak_in=max(peak_in,r2[back&inside[:,None]].max(initial=0))
        low_out=min(low_out,r2[back&~inside[:,None]].min(initial=1))
    result=dict(centre_pass=bool(valid and seen.all()),centres_past_end=int(seen.sum()),max_inner_mm=1000*np.sqrt(peak_in),min_outer_mm=1000*np.sqrt(low_out))
    (folder/'mesh.json').write_text(json.dumps(result,indent=2))
    print(name,result,flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:check(k)
