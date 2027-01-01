from cpedal40 import XML,mj,np

def ring_model(origin):
    spec=mj.MjSpec.from_file(str(XML))
    spec.meshdir=str(XML.parent)
    n=32
    for i in range(n):
        a=2*np.pi*i/n
        spec.worldbody.add_geom(name=f'rim{i}',type=mj.mjtGeom.mjGEOM_BOX,
          pos=origin+.054*np.array([0,np.cos(a),np.sin(a)]),
          quat=[np.cos(a/2),np.sin(a/2),0,0],
          size=[.0025,.014,.068*np.tan(np.pi/n)],rgba=[1.,.48,.03,1.],
          friction=[.25,.001,.001],solref=[.004,1],priority=1)
    return spec.compile()
