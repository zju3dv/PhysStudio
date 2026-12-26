"""Run: python simulate.py OUT [--device cpu] [--frames 240]."""
import argparse
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import warp as wp
import physics as k
from model import (AREA, BOTTOM, STEPS, HZ, N, R, DX, MAX_DROPS,
                   LEVELS, FIELDS, FPS, motion, BULB_R, BULB_BASE_R, BULB_WALL, DOME_Z)


def shell():
    # Moulded mid-surface. The shoulder meets the cylinder tangentially.
    rings = []
    for j in range(32):
        u = min(j / 6., 1.)
        rings.append((BULB_BASE_R + (BULB_R-BULB_BASE_R)*u*u*(3.-2.*u), j))
    for j in range(1,9):
        angle = j*math.pi/18.
        rings.append((BULB_R*math.cos(angle), DOME_Z + BULB_R*math.sin(angle)))
    points, faces, starts, counts = [], [], [], []
    for j,(r,z) in enumerate(rings):
        n = 32 if j < 37 else (16 if j<39 else 8)
        starts.append(len(points))
        counts.append(n)
        for i in range(n):
            a = (i + (0.5 if j%2 and j<37 else 0.))*2*math.pi/n
            points.append((r*math.cos(a),r*math.sin(a),z))
        if j == 0:
            continue
        def lo(i):
            return starts[-2] + i % counts[-2]
        def hi(i):
            return starts[-1] + i % n
        for i in range(n):
            if counts[-2]==n:
                t = i+(j%2)
                faces += [(lo(t-1),lo(t),hi(i)),(lo(t),hi(i+1),hi(i))]
            else:
                a = 2*i
                faces += [(lo(a),lo(a+1),hi(i)),(lo(a+1),hi(i+1),hi(i)),
                          (lo(a+1),lo(a+2),hi(i+1))]
    top = len(points)
    points.extend([(0,0,DOME_Z+BULB_R),(0,0,0)])
    for i in range(counts[-1]):
        faces.append((hi(i),hi(i+1),top))
    for i in range(32):
        faces.append(((i+1)%32,i,top+1))
    x = np.array(points)
    tri = np.array(faces, np.int32)
    a,b,c = x[tri].transpose(1,0,2)
    e = b-a
    g = c-a
    l = np.linalg.norm(e,axis=1)
    d = np.sum(e*g,axis=1)/l
    h = np.linalg.norm(np.cross(e,g),axis=1)/l
    ref = np.array([1/l,-d/(l*h),1/h,l*h*0.5]).T.copy()
    ref[-32:,3] = 0.
    neighbors = [set() for p in points]
    mass = np.zeros(len(x))
    for t,area in zip(tri,ref[:,3]):
        for u in t:
            neighbors[u].update(set(t)-{u})
            mass[u] += area*0.00092*BULB_WALL/3
    adj = np.zeros((len(x),max(map(len,neighbors))+1),np.int32)
    for i,group in enumerate(neighbors):
        adj[i,0] = len(group)
        adj[i,1:len(group)+1] = sorted(group)
    # Mass scaling for the damped low-frequency squeeze.
    im = np.where(x[:,2]<=1.01,0.,1./np.maximum(0.013,mass*40.))
    return x.astype('f'),tri,ref.astype('f'),adj,im.astype('f')


def sources():
    q = (np.arange(N)-N//2)*DX
    rr = q[:,None]**2+q[None,:]**2
    mask = rr < R*R
    def bell(width):
        b = np.exp(-0.5*rr/width**2)*mask
        return b/b.sum()/DX**2
    shape = np.zeros((4,N,N),'f')
    shape[0] = bell(1.85)-mask/mask.sum()/DX**2
    shape[1] = bell(1.8)-bell(3.55)
    return shape


def run(out,frames,device,graph,track=motion):
    out.mkdir(parents=True,exist_ok=True)
    state_dir = out/'states'
    state_dir.mkdir(exist_ok=True)
    x0,t,m,adj,im = shell()
    np.savez(out/'mesh.npz',rest=x0,tri=t)
    ctrl = np.array([track(i/STEPS) for i in range(frames*STEPS+1)],'f')
    init = np.zeros(len(FIELDS),'f')
    init[7:9] = [(h-BOTTOM)*AREA for h in LEVELS]
    n = len(x0)
    x = wp.array(x0,dtype=wp.vec3)
    rest = wp.array(x0,dtype=wp.vec3)
    v,f,dv = [wp.zeros(n,dtype=wp.vec3) for _ in range(3)]
    tri = wp.array(t,dtype=wp.vec3i)
    ref = wp.array(m,dtype=wp.vec4)
    neighbors = wp.array(adj,dtype=int)
    inv = wp.array(im,dtype=float)
    h,w,curv = [wp.zeros((2,N,N),dtype=float) for _ in range(3)]
    shape = wp.array(sources(),dtype=float)
    imp = wp.zeros(3,dtype=float)
    tick = wp.zeros(1,dtype=int)
    s = wp.array(init,dtype=float)
    control = wp.array(ctrl,dtype=wp.vec3)
    drops = wp.zeros((MAX_DROPS,6),dtype=float)
    def block():
        for _ in range(4):
            wp.launch(k.clear,1,[s])
            wp.launch(k.membrane,len(t),[x,tri,ref,f,dv,s])
            wp.launch(k.flexure,n,[x,rest,neighbors,f])
            wp.launch(k.hydraulic,1,[s,control,tick,drops,h,imp])
            wp.launch(k.advance,n,[x,v,inv,f,dv,s,control,tick])
            wp.launch(k.next_step,1,[tick])
        dims = (2,N,N)
        wp.launch(k.curvature,dims,[h,curv])
        wp.launch(k.waves_v,dims,[h,w,curv,imp,shape])
        wp.launch(k.waves_h,dims,[h,w,imp,shape])
        wp.launch(k.clear_impulse,3,[imp])
    wp.load_module(module=k,device=device)
    group = 8 if graph else 1
    if graph:
        with wp.ScopedCapture(device=device) as capture:
            for _ in range(group):
                block()
    start = time.monotonic()
    print('frame   x     z    gap   bulb   tube  pres  held   out/in   Jmin  stretch  wave',flush=True)
    for frame in range(frames):
        # Sample after one initial block so frame zero also has a gas state.
        for j in range(1 if frame==0 else STEPS//(group*4)):
            if frame==0:
                block()
            elif graph:
                wp.capture_launch(capture.graph)
            else:
                block()
        state = s.numpy().copy()
        water = h.numpy()
        if not np.isfinite(state).all() or not np.isfinite(water).all() or state[15]<0.08:
            raise RuntimeError('Instability at frame %d: %s'%(frame,state))
        pos = ctrl[frame*STEPS+3]
        if frame%5==0 or frame==frames-1:
            print(('%4d %5.1f %5.1f %5.2f %6.1f %6.1f %5.0f %5.1f %2d/%2d %6.3f %6.3f %6.3f')%
                  (frame,*pos,*state[[0,2,4,5,9,10,15,14]],abs(water).max()),flush=True)
        file = state_dir/('%04d.npz'%frame)
        with file.with_suffix('.tmp').open('wb') as handle:
            np.savez(handle,frame=frame,t=(frame+4/STEPS)/HZ,pose=pos,x=x.numpy(),
                     v=v.numpy(),s=state,drops=drops.numpy(),h=water,w=w.numpy())
        os.replace(file.with_suffix('.tmp'),file)
    meta = dict(frames=frames,fps=FPS,physical_hz=HZ,substeps=STEPS,device=str(device),
                warp=wp.__version__,fields=FIELDS,seconds=time.monotonic()-start)
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--frames',type=int,default=240,choices=range(1,241),metavar='1..240')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--no-graph',action='store_true')
    args = p.parse_args()
    wp.init()
    with wp.ScopedDevice(args.device):
        run(args.out,args.frames,args.device,wp.get_device().is_cuda and not args.no_graph)
