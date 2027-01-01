"""Inazawa et al. (2021). Lengths in mm, angles in radians."""
import numpy as np
from math import pi, atan2, sin, cos, asin, acos, sqrt, hypot

L, N, RC = 70, 36, 90
BODY = (N+1)*L  # full support of all windows in (3)
CASES = ['junction', 'shear', 'blockage', 'diameter', 'fig9']

class Pipe:
    def __init__(self, d, pitch, rin, axis, rot):
        self.d, self.axis, self.rot = d, axis, rot
        r, b = (d-56)/2, pitch/(2*pi)
        self.alpha = a = atan2(b,r)
        self.tau = b/(r*r+b*b)
        self.wind = (BODY, r/(r*r+b*b), self.tau, 0)
        # Eqs. 13-18. Each tuple is (length, curvature, torsion, end twist).
        beta = pi/2 + asin(rin/(r-rin))
        line = (sqrt((r-rin)**2-rin**2)-RC*(1-sin(a)))/cos(a)
        assert line >= 0
        self.guide = [(beta*rin/cos(a), cos(a)**2/rin, sin(a)*cos(a)/rin, 0),
                      (line,0,0,pi/2), (RC*(pi/2-a),1/RC,0,0)]
        self.g = sum(x[0] for x in self.guide)

small = Pipe(194,501,31,24.2,.348)
large = Pipe(290,556,53,27.1,.187)
longpitch = Pipe(194,600,31,17.2,.343)

def dodge(case):
    if case == 'junction':
        return [(100*pi/2,.01,0,pi)]
    if case == 'shear':
        return [(RC*acos(1-100/(4*RC)),1/RC,0,pi)]*4
    if case == 'blockage':
        arc = RC*acos(1-48.5/(2*RC))
        # Sec. 5.3 prints five entries for four twists. Apply zero to line 7.
        return [(arc,1/RC,0,pi),(arc,1/RC,0,0),(30,0,0,0),
                (arc,1/RC,0,pi),(arc,1/RC,0,-pi/2)]
    if case in ('diameter','fig9'):
        return [(0,0,0,0)]
    raise ValueError(case)

def control(t,h,lt,lh,mode):
    # Rates per mm of shift. Solve (20),(23)-(27) before dividing by lh.
    st,sh = sin(t.alpha),sin(h.alpha)
    if mode == 4:
        rt,rh = -st/t.axis,-sh/h.axis
    elif mode == 3:
        # rt,rh are rolling rates. Equal viscous coefficients, eq. 26.
        A = [[lt*t.axis,lh*h.axis],[t.rot-1,1-h.rot]]
        y = [-lt*st-lh*sh,h.tau-t.tau+2*cos(t.alpha)/t.d-2*cos(h.alpha)/h.d]
        rt,rh = np.linalg.solve(A,y)
    else:
        raise ValueError(mode)
    return np.array([rt-t.tau, rh-h.tau-(rt-t.tau),
                     -t.rot*rt+2*cos(t.alpha)/t.d, t.axis*rt+st,h.axis*rh+sh])

def angles(parts,head,psi):
    # Integral of kappa*exp(i*psi) on each clipped joint window, eqs. 1-5.
    j = np.arange(1,N+1)
    z = np.zeros(N,complex)
    for length,k,tau,twist in parts:
        lo = np.clip(head-(j+1)*L,0,length)
        hi = np.clip(head-(j-1)*L,0,length)
        width = hi-lo
        z += k*width*np.sinc(tau*width/(2*pi))*np.exp(1j*(psi+tau*(lo+hi)/2))
        head -= length
        psi += tau*length+twist
    return np.where(j%2,-z.imag,z.real)

def run(case,mode=3,step=1.0):
    t = {'diameter':large,'fig9':longpitch}.get(case,small)
    h = small
    mid = dodge(case)
    end = t.g+sum(x[0] for x in mid)+h.g
    # x=0 at entry into tail guide. Integrate with midpoint rule.
    x = np.linspace(0,end+BODY,int(np.ceil((end+BODY)/step))+1)
    def rates(u):
        return control(t,h,max(BODY-u,0),max(u-end,0),mode)
    paths = np.array([rates(u) for u in (x[:-1]+x[1:])/2])
    integral = np.vstack([np.zeros(5),np.cumsum(paths*np.diff(x)[:,None],axis=0)])
    q = []
    for u,(psi,diff,rot,_,_) in zip(x,integral):
        p = [t.wind]+t.guide+mid+list(reversed(h.guide))+[h.wind]
        # Head guide twists belong at the end of its straight, as in Table 1.
        symmetric = case in ('diameter','fig9')
        p[3] = (*p[3][:3],pi+diff if symmetric else rot)
        if not symmetric:
            i = 3+len(mid)
            p[i] = (*p[i][:3],p[i][3]-rot)
        q.append(angles(p,BODY+u,psi))
    return x,np.array(q),integral,t.g,end-h.g
