"""Replay-only optical sampling of a recorded granular MPM simulation.

Run in the simulation environment, e.g.
    python -m dynamic_duo.sand_samples SIM CACHE --frames 72,104,143
Then call GrainCloud.points from Blender with the cached support parameters.
No new dynamic degrees of freedom or additional particle trajectories are
introduced. Row IDs, centered exposure and palettes are invariant across frames.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def sample_count(n):
    """Keep the render budget near 2.7 million optical samples."""
    return 2 * int(np.clip(round(1_340_000 / n), 8, 64))


def _dot(x, y):
    return np.einsum('ij,ij->i', x, y)


def _triangle_d2(p, tri):
    a, b, c = tri.transpose(1, 0, 2)
    u, v, w = b - a, c - a, p - a
    n = np.cross(u, v)
    d = np.maximum(_dot(n, n), 1.e-30)
    i = _dot(np.cross(w, v), n)
    j = _dot(np.cross(u, w), n)
    best = np.where((i >= 0) & (j >= 0) & (i + j <= d), _dot(w, n)**2 / d, np.inf)
    for s, t in ((a, b), (b, c), (c, a)):
        edge, q = t - s, p - s
        r = np.clip(_dot(q, edge) / np.maximum(_dot(edge, edge), 1.e-30), 0., 1.)
        delta = q - r[:, None] * edge
        best = np.minimum(best, _dot(delta, delta))
    return best


def cloth_clearance(p, tri, tree, limit, workers):
    """Exact closest distance out to limit, including open rim edges."""
    centroid = tri.mean(axis=1)
    radius = np.linalg.norm(tri - centroid[:, None], axis=2).max(axis=1)
    hits = tree.query_ball_point(centroid, radius + limit, workers=workers)
    ids = np.repeat(np.arange(len(tri)), [len(h) for h in hits])
    pid = np.concatenate(hits).astype(int)
    best = np.full(len(p), limit**2)
    for first in range(0, len(pid), 100000):
        block = slice(first, first + 100000)
        np.minimum.at(best, pid[block], _triangle_d2(p[pid[block]], tri[ids[block]]))
    return np.sqrt(best)


def support(state, faces, spacing, workers=2):
    """Estimate local support in SI units from sand centers only.

    The four pigments are the same simulated material. Use the local mean
    distance to neighbors at several ranks to reduce jumps when IDs swap.
    Limit support both absolutely and by the first few same-material neighbors.
    A sparse gap cannot spread kernels arbitrarily. A terminal grain in a
    strand retains an individual packet. Fabric triangles further clip the
    full sphere of possible sample offsets, including the shutter excursion.
    """
    from scipy.spatial import cKDTree

    p = state['x'].astype(np.float64)
    tree = cKDTree(p)
    ranks = np.arange(3, 15)
    dist, ids = tree.query(p, k=ranks + 1, workers=workers)
    estimate = (dist * np.cbrt(4 * np.pi / (3 * ranks))).mean(1)
    h = np.clip(1.24 * estimate, .88 * spacing, 2.38 * spacing)
    # Additional dispersion along the stream comes from the recorded shutter.
    # Near the floor, reduce vertical extent and let the floor occlude samples
    # below it. Clamping points one by one would shift the parent centroid.
    vertical = np.minimum(1., .46 + .54 * np.maximum(p[:, 2], 0.) / h)
    clearance = cloth_clearance(p, state['fem'][faces], tree, 4.2 * spacing, workers)
    return dict(support=h.astype('f'), vertical=vertical.astype('f'),
                clearance=clearance.astype('f'))


def _templates(count, rng):
    """Relax an antithetic ensemble to suppress dots and hard packet edges."""
    k = count // 2
    a = rng.normal(size=(128, k, 3)).astype('f')
    a *= np.float32(.91) * rng.uniform(0., 1., (128, k, 1)).astype('f')**.47 / (
        np.linalg.norm(a, axis=2, keepdims=True) + 1.e-8)
    for _ in range(5):
        cloud = np.concatenate((a, -a), axis=1)
        d = a[:, :, None] - cloud[:, None]
        r2 = np.einsum('ijkl,ijkl->ijk', d, d)
        reach = .76 * count**(-1 / 3)
        weight = np.maximum(reach / np.sqrt(r2 + 1.e-12) - 1., 0.)
        a += .25 * np.einsum('ijk,ijkl->ijl', weight, d)
        a /= np.maximum(1., np.linalg.norm(a, axis=2, keepdims=True))
    return a


class GrainCloud:
    """Fixed optical identities attached to each original material point."""
    def __init__(self, color, spacing, count=None, seed=508312):
        self.n = len(color)
        self.count = count or sample_count(self.n)
        if self.count % 2:
            raise ValueError('Each parent needs paired samples')
        rng = np.random.default_rng(seed)
        k = self.count // 2
        template = _templates(self.count, rng)
        self.offset = template[rng.integers(0, len(template), self.n)]
        # Signed stratified exposure times. Each pair has opposite offsets,
        # identical radii and opposite exposure times, preserving centroids.
        self.tau = ((np.arange(k, dtype='f') + .5) / self.count)[None, :, None]
        self.tau = self.tau * rng.choice(np.array([-1., 1.], 'f'), (self.n, k, 1))
        palette = np.array([[.98, .42, .61], [.085, .305, .57],
                            [.82, .11, .245], [.84, .81, .77]], 'f')
        # Exactly preserve the recorded color histogram. Most optical grains
        # use a fixed pigment permutation to represent fine mixing.
        ids = np.stack([color if i % 16 == 0 else rng.permutation(color)
                        for i in range(self.count)], axis=1)
        shade = rng.uniform(.65, 1.33, (self.n, self.count, 1)).astype('f')
        self.rgb = (palette[ids] * shade).reshape(-1, 3)
        base = .57 * spacing / self.count**(1 / 3)
        jitter = rng.uniform(.77, 1.21, (self.n, k)).astype('f')
        self.radii = (base * jitter).astype('f')

    def points(self, x, v, cache, shutter_ms=4., scale=1., radius_scale=1.):
        """Return float32 centers, RGB pigments and radii for Cycles."""
        dt = .001 * shutter_ms
        span = scale * cache['support']
        radii = self.radii * radius_scale
        # Solidified cloth has thickness .55 mm, centered on the FEM surface.
        free = np.maximum(0., cache['clearance'] - .00029 - radii.max(1))
        cap = span + .5 * dt * np.linalg.norm(v, axis=1)
        factor = np.minimum(1., free / np.maximum(1.e-12, cap))
        delta = self.offset * span[:, None, None]
        delta[:, :, 2] *= cache['vertical'][:, None]
        delta += self.tau * dt * v[:, None]
        delta *= factor[:, None, None]
        pts = np.empty((self.n, self.count, 3), 'f')
        pts[:, 0::2] = x[:, None] + delta
        pts[:, 1::2] = x[:, None] - delta
        return pts.reshape(-1, 3), self.rgb, np.repeat(radii.ravel(), 2)


def prepare(sim, out, frames=None, workers=2, wait=0.):
    cfg = json.loads((sim / 'config.json').read_text())
    if cfg['case'] != 'sand':
        raise ValueError('Expected a dry sand run')
    with np.load(sim / 'static.npz') as data:
        faces = data['faces']
    out.mkdir(exist_ok=True, parents=True)
    meta = dict(sim=str(sim.resolve()), particles=cfg['initial'], spacing=cfg['spacing'],
                samples=sample_count(cfg['initial']), code=hashlib.sha256(
                    Path(__file__).read_bytes()).hexdigest())
    manifest = out / 'samples.json'
    if manifest.exists() and meta != json.loads(manifest.read_text()):
        raise ValueError('Choose a fresh cache for a different source')
    if not manifest.exists():
        manifest.write_text(json.dumps(meta, indent=2))
    for i in frames if frames is not None else range(cfg['frames']):
        path = sim / 'frames' / f'{i:05d}.npz'
        dst = out / path.name
        if dst.exists():
            continue
        start = time.monotonic()
        while not path.is_file() and time.monotonic() - start < wait:
            time.sleep(1.)
        with np.load(path) as state:
            data = support(state, faces, cfg['spacing'], workers)
        tmp = dst.with_suffix('.tmp.npz')
        np.savez(tmp, **data)
        tmp.replace(dst)
        print(i, 'support mm', np.round(1.e3 * np.percentile(data['support'], [5, 50, 95]), 2),
              's', round(time.monotonic() - start, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sim', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--frames', help='Comma-separated indices, default all')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--wait', type=float, default=0.)
    args = parser.parse_args()
    prepare(args.sim, args.out, list(map(int, args.frames.split(','))) if args.frames else None,
            args.workers, args.wait)
