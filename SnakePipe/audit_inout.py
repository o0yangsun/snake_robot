"""Audit transfer via free end, external wrap and support over last 3 s."""
from inout40 import *
def verify():
    m=make()
    assert m.nu==40 and abs(m.opt.timestep-.001)<1e-9
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    m.geom_group[-41:]=4
    group=np.array([1,0,0,0,0,0],dtype=np.uint8)
    hit=np.zeros(1,dtype=np.int32)
    def ray(pt,vec):return mj.mj_ray(m,d,np.array(pt,float),np.array(vec,float),group,1,-1,hit)
    for a in np.arange(32)*np.pi/16:
        vec=np.array([0,np.cos(a),np.sin(a)])
        p=np.array([-.5,0,.2])
        assert abs(ray(p,vec)-.097)<1e-6
        assert abs(ray(p+.3*vec,-vec)-.2)<1e-6
        assert abs(ray(p+[.6,0,0]+.098*vec,[-1,0,0])-.1)<1e-6
    assert ray([-.3,0,.2],[1,0,0])<0
    assert abs(rate('E',52,2000,100)[0])<=.03
    print('PASS pipe ID 194 OD 200 mm, clear end, actuators, E rate')
def audit(name):
    p=ROOT/name
    meta=json.loads((p/'metrics.json').read_text())
    state=np.load(p/'states.npz')
    t=state['t']
    q=state['qpos']
    assert np.isfinite(q).all() and np.allclose(np.diff(t),.02)
    assert abs(meta['p95_mm']-np.percentile(state['depth'],95))<1e-7
    m=make()
    d=mj.MjData(m)
    rows=[]
    maxx=np.full(41,-1e6)
    valid=True
    centres_seen=np.zeros(41,dtype=bool)
    centres_valid=True
    for pose in q:
        d.qpos[:]=pose
        mj.mj_kinematics(m,d)
        x,y,z=(d.xpos[-41:]*1000-[0,0,200]).T
        mat=d.xmat[-41:].reshape(-1,3,3).transpose(0,2,1)
        centre=(m.geom_pos[-41:,None,:]@mat)[:,0,:]+d.xpos[-41:]-[0,0,.2]
        centres_seen|=centre[:,0]>0
        if np.any((centre[:,0]<-.003)&(np.hypot(centre[:,1],centre[:,2])>.0985)&~centres_seen):
            centres_valid=False
        r=np.hypot(y,z)
        inside=(x<0)&(r<98.5)
        outside=(x<0)&(r>=98.5)
        maxx=np.maximum(maxx,x)
        if np.any(outside&(maxx<0)):valid=False
        close=outside&(r<180)
        turns=abs(np.diff(np.unwrap(np.arctan2(z,y)))[close[:-1]&close[1:]].sum())/(2*np.pi)
        rows.append([inside.sum(),outside.sum(),close.sum(),turns,x.max(),r.max(),z.min(),x[0],x[-1]])
    a=np.array(rows)
    np.savetxt(p/'wrap.csv',np.column_stack((t,a)),delimiter=',',header='time_s,inside,outside,near,turns,max_x_mm,max_radius_mm,min_z_relative_mm,head_mm,tail_mm',comments='',fmt='%.6f')
    ok=(a[:,2]==41)&(a[:,3]>=2)&(a[:,4]<-30)
    idx=np.flatnonzero(~ok)
    i=idx[-1]+1 if len(idx) else 0
    hold=t[-1]-t[i] if i<len(t) else 0
    transfer=bool(hold>=3 and centres_valid and centres_seen.all() and (maxx>0).all())
    result=dict(via_end=bool(centres_valid and centres_seen.all()),origin_check=valid,min_forward_x_mm=maxx.min(),final_inside=int(a[-1,0]),final_near=int(a[-1,2]),turns=a[-1,3],
        max_turns=a[:,3].max(),final_radius_mm=a[-1,5],tail_mm=a[-1,8],hold_s=hold,wrapped_s=t[i] if i<len(t) else None,
        transfer=transfer,accepted=transfer and meta['limits_ok'])
    (p/'audit.json').write_text(json.dumps(result,indent=2))
    print(name,meta['reason'],np.round([meta['peak_mm'],meta['p95_mm'],meta['max_deg'],a[-1,2],a[-1,3],a[-1,5],hold,maxx.min()],3),transfer,flush=True)
if __name__=='__main__':
    verify()
    for name in sys.argv[1:]:audit(name)
