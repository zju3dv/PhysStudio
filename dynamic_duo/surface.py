"""Reconstruct closed external render surfaces from Dynamic Duo particle states.

Run with the simulation interpreter before Blender. Fluid and FEM states remain
untouched. Uses mass deposition, Gaussian filtering and dual-grid surface nets.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix


def density(x, spacing, volume_ratio, pitch, sigma):
    # Lock the sampling grid to world coordinates, even as active bounds change.
    pad = int(np.ceil(3.5*sigma/pitch)) + 2
    low = np.floor(x.min(0)/pitch).astype(int) - pad
    dims = np.ceil(x.max(0)/pitch).astype(int) - low + pad + 1
    a = np.zeros(dims, np.float32)
    p = x/pitch - low.astype('f')
    ijk = np.floor(p).astype(np.int32)
    abc = p-ijk
    vol = np.asarray(volume_ratio).reshape(-1) * (spacing/pitch)**3
    for d in np.ndindex(2,2,2):
        i,j,k = d
        weights = vol
        for axis,side in enumerate(d):
            weights = weights * (abc[:,axis] if side else 1-abc[:,axis])
        np.add.at(a, (ijk[:,0]+i,ijk[:,1]+j,ijk[:,2]+k), weights)
    ndi.gaussian_filter(a,sigma/pitch,output=a,mode='constant',truncate=3.5)
    return a,low


def surface_nets(density,level):
    """Place one vertex at the mean of a cut cube's edge intersections.

    The four cubes sharing a crossed grid edge form one outward-facing quad.
    """
    inside = density>level
    stride = np.array(density.strides)//density.itemsize
    grid = density.ravel()
    cuts, cells = [], []
    for axis in range(3):
        j,k = (axis+1)%3, (axis+2)%3
        edges = np.nonzero(np.diff(inside,axis=axis))
        ijk = np.array(edges,dtype=np.int32).T
        start = np.asarray(ijk@stride,dtype=np.int32)
        end = start+stride[axis]
        d = (level-grid[start])/(grid[end]-grid[start])
        pt = ijk.astype(np.float32)
        pt[:,axis]+=d
        cuts.append(pt)
        # These neighboring cube origins run counterclockwise around +axis.
        near = start[:,None] - np.array([0,stride[j],stride[j]+stride[k],stride[k]],'i')
        flip = grid[start]<level
        near[flip] = near[flip,::-1]
        cells.append(near)
    pt = np.concatenate(cuts)
    _,quad = np.unique(np.concatenate(cells),return_inverse=True)
    quad = quad.reshape(-1,4).astype('i')
    if not quad.size:
        return np.empty((0,3),'f'),quad
    n = int(quad.max()) + 1
    norm = np.bincount(quad.ravel(),minlength=n).astype('f')
    verts = np.zeros((n,3),'f')
    for col in quad.T:
        for axis in range(3):
            verts[:,axis]+=np.bincount(col,weights=pt[:,axis],minlength=n)
    return verts/norm[:,None],quad


def smooth(v,q,passes):
    # Taubin's alternating positive/negative filter avoids the rapid shrinkage
    # of positive-only averaging. Preserve low frequencies and filter grid noise.
    if len(q):
        a,b = q.ravel(),np.roll(q,1,axis=1).ravel()
        norm = np.bincount(a).astype('f')
        avg = csr_matrix((1/norm[a],(a,b)),shape=(len(v),len(v)))
        for _ in range(passes):
            v += .72*(avg@v-v)
            v -= .55*(avg@v-v)
    return v


def reconstruct(cfg, state):
    x = state['x']
    if not len(x):
        return np.empty((0,3),'f'),np.empty((0,4),'i')
    s = cfg['spacing']
    honey = cfg['case']=='honey'
    pitch = (.72 if honey else 1.1)*s
    field,low = density(x,s,state['J'],pitch,(1.13 if honey else 1.28)*s)
    v,q = surface_nets(field,.365 if honey else .425)
    v = smooth(v,q,7 if honey else 4)
    return ((v+low)*pitch).astype('f'), q


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sim',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--step',type=int,default=1)
    p.add_argument('--count',type=int,help='Stop before this global frame index')
    p.add_argument('--wait-seconds',type=float,default=0.,help='Timeout per unfinished simulation frame')
    p.add_argument('--frames',help='Comma-separated global indices')
    args=p.parse_args()
    cfg=json.loads((args.sim/'config.json').read_text())
    if cfg['case']=='sand':
        raise ValueError('Sand is rendered from individual grains. No surface is needed.')
    args.out.mkdir(parents=True,exist_ok=True)
    files = (args.sim/'config.json',Path(__file__))
    record = {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    manifest = args.out/'surface.json'
    if manifest.exists() and json.loads(manifest.read_text())!=record:
        raise RuntimeError('Surface metadata changed. Please choose a fresh output directory.')
    tmp = args.out/f'surface_{args.start}.json.tmp'
    tmp.write_text(json.dumps(record,indent=2))
    tmp.replace(manifest)
    frames = list(map(int,args.frames.split(','))) if args.frames else range(args.start,args.count or cfg['frames'],args.step)
    for i in frames:
        dest=args.out/f'{i:05d}.npz'
        if dest.exists():
            continue
        begin=time.perf_counter()
        while not (args.sim/'frames'/dest.name).is_file() and time.perf_counter()-begin<args.wait_seconds:
            time.sleep(.5)
        with np.load(args.sim/'frames'/dest.name) as state:
            verts,faces=reconstruct(cfg,state)
        tmp = dest.with_suffix('.tmp.npz')
        np.savez(tmp,verts=verts,faces=faces)
        tmp.replace(dest)
        print(f'{i:05d} {len(verts)} verts {len(faces)} faces {time.perf_counter()-begin:.3f}s',flush=True)


if __name__=='__main__':
    main()
