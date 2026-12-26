from sharpa import *
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from functools import lru_cache

@lru_cache
def model(side):
    return Wave(side)

@lru_cache
def finger(side,idx):
    h=model(side)
    i,V=h.pads[idx]
    hard=next((M,path) for k,M,path,rubber in h.vis if k==i and not rubber)
    M,path=hard
    W=np.unique(stl(path),axis=0)@M[:3,:3].T+M[:3,3]
    W=W[ConvexHull(W).vertices]
    V=V[ConvexHull(V).vertices]
    start=[0,5,9,13,17][idx]
    joints=h.joints[start+1:i+1]
    return V,W,joints,h.bounds[start:i].T.copy()

def base(a=.055,b=.152,c=.055):
    d=np.sqrt(.5)
    return T(np.array([[-d,d,0],[0,0,-1],[-d,-d,0]]),[a,b,c])

def fk_finger(Z,q,joints):
    for v,(_,m,n,_,_) in zip(q,joints):
        Z=Z@m@T(rotate(n,v))
    return Z

def target(face,theta,r=.020):
    n=split(face)[0]
    u=np.array([0,0,-1]) if n[0] else np.array([-1,0,0])
    return n*(HALF-.00038)+rotate(n,theta)@u*r

def fit(idx,root,face,p,side='right',q0=None,verbose=False):
    n=split(face)[0]
    V,W,joints,bounds=finger(side,idx)
    ref=np.array([.42,0.,.63,.25])
    if idx==4: ref=np.r_[.02,ref]
    def err(q,info=False):
        Z=fk_finger(root,q,joints)
        axis=Z[:3,:3].T@n
        h=V@axis
        m=h.min()
        cp=np.average(V,weights=np.exp((m-h)*7800),axis=0)
        x=Z[:3,:3]@cp+Z[:3,3]
        x+=n*(m-axis@cp)
        clear=(W@axis).min()+Z[:3,3]@n-HALF
        E=(x-p)*1e3
        if info:
            if verbose: print(np.round(q,3),'error',np.round(E,3),'clear',round(1e3*clear,3),'pose',np.round(axis,2))
            return E,clear
        return np.r_[E+5*(E@n)*n,6.*min(0.,1e3*clear-.12),(q-ref)*.25]
    opt=least_squares(err,q0 if q0 is not None else ref,bounds=bounds,max_nfev=45)
    return opt.x,err(opt.x,True)
if __name__=='__main__':
    for idx,face in [(1,'R'),(4,'U')]:
        for t in [-.785,0,.785]:
            fit(idx,base(),face,target(face,t),verbose=True)

def mount(a=.053,b=.163,c=.053,roll=-.24):
    pivot=np.array([0,0,.09])
    return base(a,b,c)@T(p=pivot)@T(rotate([1,0,0],roll))@T(p=-pivot)

def arc(idx,root,face,lo,hi,r=.0175,side='right',count=13):
    n=split(face)[0]
    V,W,joints,bounds=finger(side,idx)
    angles=np.linspace(lo,hi,count)
    qq=[]; tip=[]; locals=[]; M=[];clearance=[]
    for t in angles:
        q,(e,clear)=fit(idx,root,face,target(face,t,r),side)
        Z=fk_finger(root,q,joints)
        axis=Z[:3,:3].T@n
        h=V@axis
        m=h.min()
        cp=np.average(V,weights=np.exp((m-h)*7800),axis=0)
        qq.append(q);tip.append(Z[:3,:3]@cp+Z[:3,3]);M.append(Z)
        locals.append(np.r_[cp,1])
        clearance.append(clear*1e3)
    p=np.array(tip)
    dM=np.diff(M,axis=0)
    v=np.einsum('ijk,ik->ij',dM,(np.array(locals[1:])+locals[:-1])*.5)[:,:3]
    cross=np.cross(n,.5*(p[1:]+p[:-1]))
    material=np.sum(cross*v,axis=1)/np.sum(cross**2,axis=1)
    print('stroke',material.sum(),'moves',material.round(3),'clear',np.min(clearance))
    return np.array(qq)

REST=np.array([.66,.14,.39,-.05,.36, -.1,0,.61,.26, -.157,.017,.19,.14, -.156,.05,.18,.16, .036,-.08,.15,.62,.27])
SL=[slice(0,5),slice(5,9),slice(9,13),slice(13,17),slice(17,22)]

def duo(face,a=.095,b=.158,c=.003):
    X,Y,Z=np.eye(3)
    if face=='R': return T(np.column_stack((-X,-Z,-Y)),[a,b,c])
    return T(np.column_stack((-Z,X,-Y)),[c,b,a])
