"""Cube conventions. Right +X, front -Y and up +Z. Lengths in m."""
from itertools import product
import numpy as np

PITCH = 0.021
HALF = 1.5 * PITCH
FRAMES = 144
FPS = 24
NAMES = 'RLBFUD'
NORMAL = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
AXIS = dict(zip(NAMES, NORMAL))
# Move windows in global frames. All solve sequences are known inverses.
PLANS = {'solo': ("R U R' U'", 5, 31), 'duo': ("U' R U R' U", 4, 25),
         'robot': ("F R U' B L' D R' F' U", 4, 14)}
IDENTITY = np.tile(np.eye(3,dtype=int),(26,1,1))
HOME = np.array([p for p in product((-1,0,1),repeat=3) if any(p)])

def rotate(n,a):
    x,y,z=n
    w=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(a)*w+(1.-np.cos(a))*(w@w)

def split(move):
    return AXIS[move[0]],1 if move.endswith("'") else -1

def inverse(move):
    return move[0] if len(move)>1 else move+"'"

def stickers(P,Q):
    # Sticker identity is the solved color normal, even during a permutation.
    grid=np.full((5,5,5),-1)
    for i,p in enumerate(HOME):
        for c,n in enumerate(NORMAL):
            if p@n==1:
                xyz=tuple(2+P[i]+Q[i]@n)
                assert grid[xyz]==-1
                grid[xyz]=c
    assert (grid>=0).sum()==54
    return grid

def turn(P,Q,move,angle):
    n,_=split(move)
    mask=(P@n)==1
    assert mask.sum()==9
    R=rotate(n,angle)
    p,q=P.astype(float),Q.astype(float)
    p[mask]=p[mask]@R.T
    q[mask]=R@q[mask]
    return p,q

def commit(P,Q,g,move):
    n,d=split(move)
    p,q=turn(P,Q,move,d*np.pi/2)
    p,q=np.rint(p).astype(int),np.rint(q).astype(int)
    assert len(set(map(tuple,p)))==26 and np.allclose(np.linalg.det(q),1)
    # Independent 3-D bitmap permutation, no cubie transforms.
    h=g.copy()
    if move[0]=='R': h[3:,:,:]=np.rot90(g[3:,:,:],d,(1,2))
    if move[0]=='L': h[:2,:,:]=np.rot90(g[:2,:,:],-d,(1,2))
    if move[0]=='F': h[:,:2,:]=np.rot90(g[:,:2,:],d,(0,2))
    if move[0]=='B': h[:,3:,:]=np.rot90(g[:,3:,:],-d,(0,2))
    if move[0]=='U': h[:,:,3:]=np.rot90(g[:,:,3:],d,(0,1))
    if move[0]=='D': h[:,:,:2]=np.rot90(g[:,:,:2],-d,(0,1))
    assert np.array_equal(h,stickers(p,q))
    return p,q,h

def plan(scene):
    seq,first,duration=PLANS[scene]
    moves=seq.split()
    scramble=[inverse(m) for m in reversed(moves)]
    home=stickers(HOME,IDENTITY)
    P,Q,g=HOME,IDENTITY,home
    for m in scramble:
        P,Q,g=commit(P,Q,g,m)
    return moves,scramble,first,duration,home,P,Q,g

if __name__=='__main__':
    for case in PLANS:
        moves,scramble,_,_,home,P,Q,g=plan(case)
        print(case,scramble,np.count_nonzero(g!=home))
        for m in moves:
            P,Q,g=commit(P,Q,g,m)
        assert np.array_equal(home,g) and np.array_equal(Q,IDENTITY) and np.array_equal(P,HOME)
