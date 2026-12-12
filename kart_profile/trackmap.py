import numpy as np
PTS = [[111,164],[115,211],[134,240],[181,246],[236,249],[290,250],[408,258],[525,268],[583,268],[614,242],[622,179],[604,119],
       [571,101],[486,100],[408,101],[357,103],[335,121],[345,142],[376,147],[447,147],[524,150],[552,168],[551,195],[524,207],
       [466,207],[388,205],[322,195],[275,172],[248,129],[224,90],[189,78],[146,84],[117,117]]
SF_NEAR = (242, 249)
def sample(n=4000):
    P = np.array(PTS, float); m = len(P); out = []
    for i in range(m):                      # same closed Catmull-Rom as the page
        p0,p1,p2,p3 = P[(i-1)%m],P[i],P[(i+1)%m],P[(i+2)%m]
        c1 = p1+(p2-p0)/6; c2 = p2-(p3-p1)/6
        for t in np.linspace(0,1,60,endpoint=False):
            out.append((1-t)**3*p1+3*(1-t)**2*t*c1+3*(1-t)*t**2*c2+t**3*p2)
    out = np.array(out); seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([out,out[:1]]),axis=0),axis=1))]
    L = seg[-1]; s = np.linspace(0, L, n, endpoint=False)
    xy = np.c_[np.interp(s, seg, np.r_[out[:,0],out[0,0]]), np.interp(s, seg, np.r_[out[:,1],out[0,1]])]
    return xy, L
def heading_from(xy, start_frac, dir=1):
    n = len(xy); k = int(round(start_frac*n)) % n
    seq = np.roll(xy, -k, axis=0) if dir > 0 else np.roll(xy[::-1], -(n-1-k), axis=0)
    d = np.diff(np.vstack([seq, seq[:1]]), axis=0)
    h = -np.unwrap(np.arctan2(d[:,1], d[:,0]))   # left turns positive (screen y points down)
    return h - h[0]
def sf_frac(xy):
    return np.argmin(np.hypot(xy[:,0]-SF_NEAR[0], xy[:,1]-SF_NEAR[1]))/len(xy)
