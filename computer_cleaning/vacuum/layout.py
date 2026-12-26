"""Shared millimetre geometry and prescribed handheld motion."""
import numpy as np

FRAMES, FPS, SUB, SEED = 192, 24, 12, 874
SLOW = 8
CX, HUB, R, BLADES = -12., 8.8, 24., 31
PITCH = 2*np.pi/BLADES
FINS = np.arange(-23,24)*.94
XFIN = 24.5
WIDTH = 16.
HALF_X, HALF_Q, CORNER = 8.6, 3.2, 1.45
AXIS = np.array([0., .8, .6])
TANGENT = np.array([0., .6, -.8])

def blade(r):
    u = (r-HUB)/(R-HUB)
    return .45*u - .18*u*u + .19*u**3

def blade_z(r):
    return -.65 + .65*(r-HUB)/(R-HUB)

def smooth(f, a, b):
    s = min(1., max(0., (f-a)/(b-a)))
    return s*s*(3.-2.*s)

def pose(f):
    # Arc through each return, with the lip facing the near edge of the board.
    x = -28. + 16.*smooth(f,41,55) + 16.*smooth(f,81,96) + 20.5*smooth(f,122,137)
    y = 24. - 43.*smooth(f,8,48) + 48.*smooth(f,48,89) - 48.*smooth(f,89,129) + 48.*smooth(f,129,173)
    lift = 1.-smooth(f,0,14)
    end = smooth(f,171,190)
    x += .42*np.sin(.146*f) - 21.*lift + 23.*end
    y += .48*np.cos(.21*f) + 16.*lift + 24.*end
    z = 9.3 + .54*np.sin(.14*f) + .18*np.cos(.38*f) + 22.*lift + 22.*end
    speed = 2080.*smooth(f,6,15)*(1.-smooth(f,172,182))
    return np.array([x,y,z,speed],dtype=np.float32)

def surface(x, y):
    """Upper collision envelope. Inputs broadcast over an XY grid."""
    r = np.hypot(x-CX,y)
    d = (np.arctan2(y,x-CX)-blade(r)+.5*PITCH)%PITCH-.5*PITCH
    z = np.where(r < 25., -5.9, -7.9)
    z = np.where((r <= R)&(np.abs(d)*r<.31), blade_z(r), z)
    z = np.where(r <= HUB, .32, z)
    z = np.where((r>=25.) & (r<=26.5), .52, z)
    fin = (np.abs(x-XFIN)<WIDTH/2)&(np.abs(y)<22.05)
    z = np.where(fin,-5.6,z)
    z = np.where(fin & (np.abs(y-np.rint(y/.94)*.94)<.163), .0, z)
    return z.astype('f')

def seed():
    rng = np.random.default_rng(SEED)
    # Concentrate particles in patches along the leading edges and fin ends.
    def band(n, sites, low, high, sigma):
        u = rng.integers(0,len(sites),n)
        a = rng.uniform(low, high, len(sites))
        group = rng.integers(0,len(sites),n)
        return sites[group],np.clip(a[group]+rng.normal(0,sigma,n),low,high)
    j, r = band(14000,rng.integers(0,BLADES,215),HUB+.15,R-.08,2.3)
    a = blade(r) + j*PITCH + rng.uniform(-.228,.228,len(r))/r
    xy = [np.c_[CX+r*np.cos(a),r*np.sin(a)]]
    a = rng.uniform(0,2*np.pi,2400)
    r = np.sqrt(rng.uniform(0,(HUB-.14)**2,len(a)))
    xy.append(np.c_[CX+r*np.cos(a),r*np.sin(a)])
    a = rng.uniform(0,2*np.pi,2450)
    r = rng.uniform(25.13,26.4,len(a))
    xy.append(np.c_[CX+r*np.cos(a),r*np.sin(a)])
    j, x = band(13000,rng.choice(FINS,230),-7.83,7.83,2.5)
    xy.append(np.c_[XFIN+x,j+rng.uniform(-.106,.106,len(j))])
    part = np.repeat([0,1,2,3],[len(k) for k in xy])
    p = np.vstack(xy)
    n = len(p)
    order = rng.permutation(n)
    p,part = p[order],part[order]
    z = surface(*p.T)
    assert np.min(z)>-1.
    rad = np.clip(rng.lognormal(-2.28,.48,n),.042,.28)
    # Effective response for porous particles, not inferred solid density.
    beta = np.clip(11.5/rad*rng.uniform(.71,1.38,n),46,165)
    adhesion = rng.lognormal(9.48,.65,n)
    adhesion[rng.random(n)<.033] *= 15.
    lint = rng.random(n)<.078
    beta[lint] *= 1.16
    return np.c_[p,z+rad].astype('f'),np.c_[rad,beta,adhesion].astype('f'),part,lint
