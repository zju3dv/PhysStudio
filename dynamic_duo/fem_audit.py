"""Independent FEM checks for completed or in-progress scene output.

Usage: python -m dynamic_duo.fem_audit <output> [...]
Checks saved mesh samples. The crossing test counts transverse, non-adjacent
edge-face intersections. It does not establish continuous shell separation.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def edges(f):
    return np.unique(np.sort(np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])),
                             axis=1), axis=0)


def lengths(x):
    return np.linalg.norm(x, axis=-1)


def intersections(x, faces, edge):
    tri = x[faces]
    center = tri.mean(axis=1)
    line = x[edge]
    mid = line.mean(axis=1)
    radii = lengths(tri - center[:, None]).max(1)
    other = lengths(line[:, 0] - mid)
    hits = cKDTree(mid).query_ball_point(center, radii + other.max())
    i = np.repeat(np.arange(len(hits)), [len(h) for h in hits])
    j = np.concatenate(hits).astype(int)
    keep = (lengths(mid[j] - center[i]) <= radii[i] + other[j])
    keep &= ~(faces[i, :, None] == edge[j, None]).any(axis=(1, 2))
    i, j = i[keep], j[keep]
    a, b, c = tri[i].transpose(1, 0, 2)
    e, f = line[j].transpose(1, 0, 2)
    system = np.stack((b - a, c - a, e - f), axis=-1)
    rhs = e - a
    valid = np.abs(np.linalg.det(system)) > 1.e-14
    u, v, t = np.linalg.solve(system[valid], rhs[valid, :, None])[..., 0].T
    return int(((u > 0) & (v > 0) & (u + v < 1) & (t > 0) & (t < 1)).sum())


def audit(root, stride=1):
    cfg = json.loads((root / 'config.json').read_text())
    steps = list(map(json.loads, (root / 'steps.jsonl').read_text().splitlines()))
    frames = sorted((root / 'frames').glob('*.npz'))[::stride]
    info = dict(path=str(root), steps=len(steps), recorded_samples=len(frames),
                complete=(root / 'complete.json').exists(),
                unconverged=sum(not r['converged'] for r in steps),
                max_force_imbalance_N=max(r['force_balance'] for r in steps),
                min_coupling_gap_m=min((r['min_gap'] for r in steps if r['min_gap'] >= 0),
                                       default=None),
                mean_cpu_seconds=np.mean([r['fem_seconds'] for r in steps]))
    if cfg['case'] == 'boat':
        info['max_orthogonality_error'] = max(r['affine_error'] for r in steps)
    else:
        with np.load(root / 'static.npz') as data:
            x0, faces = data['rest'], data['faces']
        edge = edges(faces)
        rest_lengths = lengths(x0[edge[:, 0]] - x0[edge[:, 1]])
        peak = 0.
        crossings = {}
        for img in frames:
            with np.load(img) as frame:
                x = frame['fem']
            peak = max(peak, float((lengths(x[edge[:, 0]] - x[edge[:, 1]]) / rest_lengths).max()))
            count = intersections(x, faces, edge)
            if count:
                crossings[str(int(img.stem))] = count
        info['max_edge_stretch'] = peak
        info['transverse_crossings_by_frame'] = crossings
    return info


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('roots', type=Path, nargs='+')
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps([audit(root, args.stride) for root in args.roots], indent=2))
