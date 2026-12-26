"""Audit saved arrays independently of Warp. Use Python without -O."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np
from series import FRAMES, FPS, HZ, DX, GRID, N, PI, LIP, COS, GAMMA, SEP, WA, INITIAL, DA, DONOR, FLOOR

def check_wells(d, m):
    a = d['state']
    b = d['drops']
    assert a.shape==(FRAMES,4,15) and b.shape==(FRAMES,4,8,5)
    assert np.all(a[:,:,[0,2,4,5]]>=-1.e-6)
    assert np.all(np.diff(a[:,:,5],axis=0)>=0.)
    # Reconstruct received and in-flight volumes independently from the parcels.
    landed = b[:,:,:,4]>0
    flying = b[:,:,:,4]<0
    assert np.all((b[:,:,:,0]>0)==(landed|flying))
    assert np.all(landed.sum(2)==a[:,:,7])
    assert np.all((b[:,:,:,0]>0).sum(2)==a[:,:,6])
    assert np.all(b[:,:,:,4][landed]>b[:,:,:,3][landed])
    assert np.all(b[:,:,:,2][flying]<0.)
    assert np.all(abs(d['pose'][flying.any((1,2)),0])<.01)
    assert np.allclose((b[:,:,:,0]*landed).sum(2),a[:,:,5],atol=3e-5)
    err = abs(a[:,:,4]-a[:,:,0]-a[:,:,2]-(b[:,:,:,0]*(flying|landed)).sum(2)).max()
    assert (a[-1,:,7]==[2,3,3,4]).all() and not flying[-1].any()
    assert np.allclose(a[-1,:,5],m['received_uL'])
    for column,name in [(3,'releases'),(4,'landings')]:
        times = b[-1,:,:,column]
        assert [np.ceil(row[row>0]*HZ).astype(int).tolist() for row in times]==m[name]
    wave = abs(a[:,:,9])+abs(a[:,:,11])
    level = INITIAL+a[:,:,5]/WA
    assert (level-wave>.1).all() and (FLOOR+level+wave+.2<7.45).all()
    assert (DONOR-a[:,:,4]/DA-abs(a[:,:,13])>FLOOR).all()
    assert abs(a[-1,:,9:13:2]).max()<.01
    print('Delivered uL',a[-1,:,5],'peak parcel balance error uL',err)
    assert err<.001
    return [a[:,:,0].sum(1),a[:,:,5].sum(1),level[:,3]+a[:,3,9]+a[:,3,11],a[:,:,7].sum(1)]

def check_bridge(d, m):
    a,p,r,h = [d[key] for key in ['state','pose','radii','surface']]
    assert a.shape==(FRAMES,11) and r.shape==(FRAMES,N) and h.shape==(FRAMES,GRID,GRID)
    live = a[:,1]>0
    first = np.flatnonzero(np.diff(live.astype(int))==1)+1
    last = np.flatnonzero(np.diff(live.astype(int))==-1)+1
    assert len(first)==len(last)==2
    assert m['contacts']==first.tolist() and m['breaks']==last.tolist()
    assert (r[live]>.067).all() and np.allclose(r[live,-1],LIP)
    assert np.allclose(a[live,3],r[live,1:].min(1),atol=1.e-6)
    for start,stop in zip(first,last):
        assert a[stop-1,3]<.2 and a[start:stop,3].max()>.45
        assert np.all(np.diff(a[stop-5:stop,3])<0)
    profile = (r[:,1:]**2+r[:,:-1]**2+r[:,1:]*r[:,:-1]).sum(1)
    volume = PI*p[:,1]*profile/(3*(N-1))
    assert abs(volume[live]-a[live,0]).max()<.001
    assert abs(p[:,2]-a[:,0]-a[:,4]-a[:,6]).max()<.001
    assert (h>=0).all() and h[:,[0,-1],:].max()==h[:,:,[0,-1]].max()==0.
    merged = np.flatnonzero(a[:,8])
    assert merged[0]>last[1] and merged[-1]==FRAMES-1
    assert m['merged']==[int(merged[0])]
    assert a[merged[0]-1,5]+a[merged[0]-1,7]<SEP
    assert a[merged[0],5]+a[merged[0],7]>=SEP
    assert h[:merged[0]].max()==0
    joined = h[merged]
    err = abs(joined.sum((1,2))*DX**2-a[merged,4]-a[merged,6]).max()
    assert err<.001 and joined[-1,GRID//2,GRID//2]>.83
    # Independent, centered-difference energy diagnostic, normalized by gamma.
    u,v = np.gradient(joined,DX,axis=(1,2))
    e = (np.sqrt(1.+u*u+v*v)-1.+.5*9.81/GAMMA*joined**2+
         (1.-COS)*(1.-np.exp(-joined/.066))).sum((1,2))*DX**2
    assert np.all(np.diff(e)<1.e-4) and e[-1]<.85*e[0]
    print('Deposits uL',a[-1,[4,6]],'peak grid error uL',err,'E/gamma mm^2',e[[0,-1]])
    return [p[:,1],a[:,3],a[:,4]+a[:,6],h[:,GRID//2,GRID//2]]

def validate(case, out, images=False):
    m = json.loads((out/'metrics.json').read_text())
    assert m['case']==case and m['frames']==FRAMES and m['fps']==FPS and m['simulation_hz']==HZ
    with np.load(out/'states.npz') as file:
        d = {key:file[key].astype(float) for key in file}
    assert all(v.shape[0]==FRAMES and np.isfinite(v).all() for v in d.values())
    curves = (check_wells if case=='wells' else check_bridge)(d,m)
    traces = json.loads((out/'traces.json').read_text())
    assert len(traces)==len(curves)
    for item,curve in zip(traces,curves):
        assert len(item['values'])==FRAMES and item['unit'].isascii()
        assert item['label'].strip() and item['label'].isascii()
        assert np.allclose(item['values'],curve,atol=.006*10**(-item['digits']),rtol=1e-6)
    if images:
        for f in range(FRAMES):
            with (out/'frames'/('%04d.png'%f)).open('rb') as file:
                head = file.read(24)
                assert head[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>2I',head[16:])==(1080,1080)
                file.seek(-12,2)
                assert file.read(8)==b'\0\0\0\0IEND'
    print('PASS',case,m['device'],out)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case',choices=['wells','bridge'])
    parser.add_argument('out',type=Path)
    parser.add_argument('--images',action='store_true')
    a = parser.parse_args()
    validate(a.case,a.out,a.images)
