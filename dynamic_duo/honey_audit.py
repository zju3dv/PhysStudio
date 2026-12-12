"""Audit the three friction runs using recorded positions, independently of Cycles."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from . import scenes


def project(i, n, xyz):
    # Same sensor fit as the split-screen comparison in render.py.
    t = i/(n-1)
    u = t*t*(3-2*t)
    center = [.021+.021*u, .021+.02*u, .14]
    a, b = np.deg2rad([47-9*u, 24+5*u])
    eye = np.array([np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)])
    right = np.array([np.cos(a), np.sin(a), 0])
    f = 82/36
    local = xyz-center
    depth = (1.088+.062*u)*f - local @ eye
    assert depth.min() > 0
    xy = local @ np.column_stack((right, (16/9)*np.cross(eye, right))) * (f/depth[:,None])
    return np.r_[.5+xy.min(0), .5-xy.max(0)]


def read(run, shift, cache, timeout=0., count=None):
    cfg = json.loads((run/'config.json').read_text())
    assert cfg['case']=='honey'
    with np.load(run/'static.npz') as static:
        rest, pins = static['rest'], static['pins']
    top = cfg['height']
    spacing = cfg['spacing']
    density = cfg['density']
    thickness = len(scenes.inlet(cfg))
    results = []
    target_t = None
    count = cfg['frames'] if count is None else count
    if not 0 < count <= cfg['frames']:
        raise ValueError("Invalid prefix length")
    for i in range(count):
        start = time.monotonic()
        filename = f'{i:05d}.npz'
        mesh = cache / filename
        while not mesh.is_file() and time.monotonic()-start < timeout:
            time.sleep(1)
        with np.load(run/'frames'/filename) as state:
            t = float(state['t'])
            k = int(state['step'])
            x = state['x_internal']
            view, feasible = state['x'], state['xhat']
            sheet, contact = state['fem'], state['contact']
            volume = state['J']
        with np.load(mesh) as data:
            vertices, quads = data['verts'], data['faces']
        expected = cfg['initial'] + thickness*int(np.floor(min(t,cfg['pour'])*cfg['speed']/spacing+1.e-8))
        assert len(x)==expected and abs(t-cfg['h']*k)<1.e-10
        assert np.all(np.isfinite(feasible)) and np.all(np.isfinite(vertices))
        assert np.min(volume)>0 and np.allclose(sheet[pins], rest[pins], atol=1.e-12,rtol=0.)
        assert len(quads) and quads.min()>=0 and quads.max()<len(vertices)
        if np.any(contact) and target_t is None:
            target_t = t
        # Measure ribbon run-out on the common downslope axis and material
        # that crosses the downstream world-space support extent.
        axis = np.deg2rad(cfg['slope'])
        down = x[:,0]*np.cos(axis) - (x[:,2]-.14)*np.sin(axis)
        disp = np.linalg.norm(x-view, axis=1)
        all_geom = np.vstack([vertices, sheet])
        all_geom[:,1] += shift
        margins = project(i,cfg.get('timeline_frames',cfg['frames']),all_geom)
        results.append(dict(index=i,step=k,t=t,n=len(x),source_mass_kg=expected*density*spacing**3,
                            ground_fraction=np.mean(x[:,2] < 2*spacing),
                            beyond_sheet_fraction=np.mean(x[:,0] > rest[:,0].max()),
                            outlet_wall_fraction=np.mean(x[:,0] > cfg['upper'][0]-cfg['dx']),
                            runout_p95_m=float(np.quantile(down,.95)),runout_max_m=float(down.max()),
                            center_of_mass_m=x.mean(0,dtype=float).tolist(),
                            maximum_sheet_drop_m=float(np.max(rest[:,2]-sheet[:,2])),
                            vertical_contact_N=float(contact[:,2].sum()),
                            inlet_offset_m=float(top-x[:,2].max()),mean_J=float(volume.mean()),
                            corrected=int(np.count_nonzero(disp)),
                            correction_max_m=float(disp.max()),framing_lbrt=margins.tolist()))
    mins=np.min([r['framing_lbrt'] for r in results],axis=0)
    return dict(mu=cfg['mu'],P=len(x),V=len(sheet),first_sampled_contact_s=target_t,
                min_screen_margin_lbrt=mins.tolist(),peak_sheet_drop_m=max(r['maximum_sheet_drop_m'] for r in results),
                peak_corrected_fraction=max(r['corrected']/r['n'] for r in results),
                peak_correction_m=max(r['correction_max_m'] for r in results),
                max_mean_J_error=max(abs(r['mean_J']-1) for r in results),frames=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sim', type=Path)
    p.add_argument('mesh',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--lane',choices=['high','mid','low'],required=True)
    p.add_argument('--wait',type=float,default=0.)
    p.add_argument('--count',type=int,help='Audit this many initial samples with the original camera clock')
    args=p.parse_args()
    result=read(args.sim,dict(high=-.246,mid=0.,low=.246)[args.lane],args.mesh,args.wait,args.count)
    payload=json.dumps(result,indent=2,allow_nan=False)
    with args.out.open('x') as fp:
        fp.write(payload+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2))
    print(result['frames'][-1])
    assert min(result['min_screen_margin_lbrt']) > .02


if __name__=='__main__':
    main()
