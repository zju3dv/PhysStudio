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
