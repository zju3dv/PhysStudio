"""Extract the Sharpa Wave visual tree and exact MJCF hinge transforms."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from puzzle import rotate,HALF,split

ROOT=Path(__file__).parent/'sharpa_wave'

def T(R=None,p=None):
    A=np.eye(4)
    if R is not None: A[:3,:3]=R
    if p is not None: A[:3,3]=p
    return A

def parse(e,k,d='0 0 0'):
    return np.fromstring(e.get(k,d),sep=' ')

def pose(e):
    q=parse(e,'quat','1 0 0 0')
    w,x,y,z=q/np.linalg.norm(q)
    S=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return T(np.eye(3)+2*(w*S+S@S),parse(e,'pos'))

def stl(path):
    data=np.fromfile(path,dtype=[('n','3f4'),('v','(3,3)f4'),('a','u2')],offset=84)
    return data['v'].reshape(-1,3)

class Wave:
    def __init__(self,side):
        self.side=side
        tree=ET.parse(ROOT/f'{side}_hand.xml').getroot()
        assets={e.get('name'):ROOT/tree.find('compiler').get('meshdir')/e.get('file') for e in tree.findall('asset/mesh')}
        self.joints=[]
        self.vis=[]
        self.sites=[]
        def visit(b,parent):
            j=b.find('joint')
            if j is not None: assert np.allclose(parse(j,'pos'),0)
            idx=len(self.joints)
            self.joints.append((parent,pose(b),parse(j,'axis') if j is not None else np.zeros(3),parse(j,'range') if j is not None else [0,0],b.get('name')))
            for geom in b.findall('geom'):
                if geom.get('class')=='visual':
                    mesh=geom.get('mesh')
                    self.vis.append((idx,pose(geom),assets[mesh],mesh.startswith('elastomer')))
            for site in b.findall('site'):
                if 'fingertip' in site.get('name'): self.sites.append((idx,parse(site,'pos')))
            for child in b.findall('body'): visit(child,idx)
        visit(tree.find('worldbody/body'),-1)
        self.bounds=np.array([j[3] for j in self.joints[1:]])
        assert self.bounds.shape==(22,2)
        self.pads=[]
        for i,M,path,rubber in self.vis:
            if rubber:
                V=np.unique(stl(path),axis=0)
                self.pads.append((i,V@M[:3,:3].T+M[:3,3]))
    def fk(self,q,wrist):
        assert np.all((q>=self.bounds[:,0]) & (q<=self.bounds[:,1]))
        a=[]
        for i,(p,m,n,_,_) in enumerate(self.joints):
            a.append(wrist@m if i==0 else a[p]@m@T(rotate(n,q[i-1])))
        return np.asarray(a)

# Offline bounded IK, using the distal tactile mesh as the contact surface.
Q=np.array([.95,.22,.42,-.18,.45,.57939793,.00325204,.47641475,.24020875,
            .61755202,.01074341,.42799455,.20982323,.62503536,.01790641,
            .35952167,.18212361,.025,.4,.07,.56,.25])
CENTER=np.array([.080,.009,.156])
DEPTH=.00036
Y=np.array([0,1,0])
Z=np.array([0,0,1])
BASE=np.column_stack((-Z,[1,0,0],-Y))
def smooth(x):
    u=np.clip(x,0,1)
    return float(u*u*u*(10.+u*(-15.+6.*u)))

def profile(t,period):
    u=t/period
    return smooth((u-.095)/.48)

def attitude(move,frac):
    n,d=split(move)
    return (0. if n[2] else np.pi/2),d*(frac-.5)*np.pi/2

def control(moves,j,t,period):
    # Contact, normal lift, swing over edge to next face, and regrasp.
    turn=profile(t,period)
    yaw,spin=attitude(moves[j],turn)
    h=t/period
    gap=-DEPTH
    aperture=0.
    if h>.615:
        u=(h-.615)/.385
        if j+1<len(moves):
            a,b=attitude(moves[j+1],0.)
            v=smooth((u-.12)/.76)
            yaw+=(a-yaw)*v
            spin+=(b-spin)*v
            aperture=np.sin(np.pi*u)**2
            gap+=.026*aperture
        else:
            aperture=smooth(u)
            gap+=.046*aperture
    elif h<0:
        aperture=smooth(-t/5)
        gap+=.019*aperture
    return yaw,spin,gap,aperture

def right(h,cmd):
    yaw,spin,gap,a=cmd
    F=rotate(Y,yaw)@rotate(Z,spin)@BASE
    q=Q.copy()
    q[[5,9,13,18]]-=a*np.array([.08,.065,.095,.16])
    q[[0,2]]-=a*np.array([.12,.17])
    q[[7,11,15]]-=.07*a
    return q,h.fk(q,T(F,F@(-CENTER-[HALF+gap,0,0])))

def left(h):
    q=Q.copy()
    q[:5]=[1.67751706,.23647789,-.04590249,-.14609248,.02590712]
    F=np.column_stack((Z,-Y,[1,0,0]))
    return q,h.fk(q,T(F,F@np.array([-.080-HALF+.00029,.009,-.15965])))

def audit(h):
    local=h.fk(Q,T())
    contacts=[]
    rigid=[]
    for i,M,path,soft in h.vis:
        A=local[i]@M
        v=stl(path)@A[:3,:3].T+A[:3,3]-CENTER
        if soft and i in [9,13,17]:
            contacts.append(v[np.argmax(v[:,0])])
        if not soft: rigid.append(v[:,0].max())
    v=np.array(contacts)
    assert abs(v[:,0]).max()<.000005 and max(rigid)<-DEPTH
    assert np.abs(v[:,1:]).max()<HALF-.004
    return v,float(-max(rigid)-DEPTH)
