from model import *
import sys
s = np.linspace(0,BODY,1001)
b = 501/(2*pi)
a = hypot(69,b)
xyz = np.column_stack([69*np.cos(s/a),69*np.sin(s/a),s*b/a])
q = angles([small.wind],BODY,0)
print(sys.executable)
print("Helix | kappa=%.8f tau=%.8f rad/mm" % (small.wind[1],small.tau))
print("36 joints | peak %.4f deg" % np.degrees(abs(q).max()))
assert np.allclose(np.linalg.norm(xyz[:,:2],axis=1),69)
print("PASS")
