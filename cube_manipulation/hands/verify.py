"""Offline audits of cached fixed-wrist Sharpa Wave / puzzle sequences.

Usage: python verify.py {solo,duo} OUT
No dynamics, IK or renderer required. Distances in metres unless specified.
"""
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from puzzle import FRAMES, FPS, PLANS, PITCH, HALF, split
from sharpa import ROOT, Wave, stl


def transform(V, M):
    return V @ M[:3, :3].T + M[:3, 3]


def ordered_faces(V, F):
    """Balanced binary hierarchy. Split triangle centres on the longest axis."""
    c = V[F].mean(axis=1)
    size = 1 << (len(c) - 1).bit_length()
    idx = (np.arange(size) * len(c) // size)[None, :]
    while idx.shape[1] > 1:
        y = c[idx]
        axis = np.ptp(y, axis=1).argmax(axis=1)
        x = y[np.arange(len(y)), :, axis]
        mid = x.shape[1] // 2
        order = np.argpartition(x, mid, axis=1)
        idx = np.take_along_axis(idx, order, axis=1).reshape(-1, mid)
    return F[idx.ravel()]


def load_meshes(h):
    meshes = []
    for link, local, path, soft in h.vis:
        V, F = np.unique(stl(path), axis=0, return_inverse=True)
        V = transform(V, local)
        meshes.append((link, V, ordered_faces(V, F.reshape(-1, 3)), soft))
    return meshes


class Surface:
    def __init__(self, mesh, M):
        self.link, V, self.F, self.soft = mesh
        self.V = transform(V, M[self.link])
        self.lo = self.V.min(axis=0)
        self.hi = self.V.max(axis=0)
        self.tree = None

    def boxes(self):
        if self.tree is None:
            a, b, c = (self.V[i] for i in self.F.T)
            lo = np.minimum(np.minimum(a, b), c)
            hi = np.maximum(np.maximum(a, b), c)
            self.tree = [(lo, hi)]
            while len(lo) > 1:
                lo = np.minimum(lo[::2], lo[1::2])
                hi = np.maximum(hi[::2], hi[1::2])
                self.tree.append((lo, hi))
        return self.tree


def straddles(A, B):
    # Test for strict crossings only, excluding tangencies and coplanar faces.
    n = np.cross(B[:, 1]-B[:, 0], B[:, 2]-B[:, 0])
    d = np.einsum('ijk,ik->ij', A-B[:, :1], n)
    tol = 1e-10*np.linalg.norm(n, axis=1)
    return (d.min(1) < -tol) & (d.max(1) > tol)


def crossings(a, b):
    """BVH broad phase, then triangle SAT with both normals and 9 edge axes."""
    A, B = a.boxes(), b.boxes()
    i = j = np.array([0])
    for level in range(max(len(A), len(B))-2, -1, -1):
        if level < len(A)-1:
            i = np.column_stack((i*2, i*2+1)).ravel()
            j = np.repeat(j, 2)
        if level < len(B)-1:
            j = np.column_stack((j*2, j*2+1)).ravel()
            i = np.repeat(i, 2)
        lo, hi = A[min(level, len(A)-1)]
        u, v = B[min(level, len(B)-1)]
        keep = ((hi[i] >= u[j]) & (lo[i] <= v[j])).all(axis=1)
        if not keep.any():
            return False
        i, j = i[keep], j[keep]
    X, Y = a.V[a.F[i]], b.V[b.F[j]]
    keep = straddles(X, Y) & straddles(Y, X)
    if not keep.any():
        return False
    X, Y = X[keep], Y[keep]
    E, G = X[:, [1, 2, 0]]-X, Y[:, [1, 2, 0]]-Y
    axes = np.cross(E[:, :, None], G[:, None, :]).reshape(-1, 9, 3)
    p, q = axes @ X.transpose(0, 2, 1), axes @ Y.transpose(0, 2, 1)
    return bool(((p.max(2) >= q.min(2)) & (q.max(2) >= p.min(2))).all(1).any())


def eligible_pairs(h, meshes):
    # Same-body, parent/child joints and the asset's explicit exclusions.
    ids = {joint[-1]: i for i, joint in enumerate(h.joints)}
    excluded = {tuple(sorted((ids[e.get('body1')], ids[e.get('body2')])))
                for e in ET.parse(ROOT / f'{h.side}_hand.xml').findall('contact/exclude')}
    pairs = np.zeros((len(meshes), len(meshes)), dtype=bool)
    for a, (i, *_) in enumerate(meshes):
        for b, (j, *_) in enumerate(meshes):
            if i < j and i != h.joints[j][0] and (i, j) not in excluded:
                pairs[a, b] = True
    return pairs


def pair_check(A, B, mask=None, cache=None, transforms=None):
    lo, hi = np.array([s.lo for s in A]), np.array([s.hi for s in A])
    u, v = np.array([s.lo for s in B]), np.array([s.hi for s in B])
    gap = np.maximum(lo[:, None]-v, u-hi[:, None]).max(axis=2)
    if mask is not None:
        gap[~mask] = np.inf
    hits = set()
    for i, j in zip(*np.where(gap < 0)):
        if cache is None:
            intersect = crossings(A[i], B[j])
        else:
            key = (i, j, transforms[A[i].link], transforms[B[j].link])
            if key not in cache:
                cache[key] = crossings(A[i], B[j])
            intersect = cache[key]
        if intersect:
            hits.add((A[i].link, B[j].link))
    return float(gap.min()), sorted(hits)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_motion(h, q, M):
    name = h.side
    require(q.shape == (FRAMES, 22) and M.shape == (FRAMES, 23, 4, 4),
            f'{name}: need all frames of 22 joints and 23 transforms')
    require(np.isfinite(q).all() and np.isfinite(M).all(), f'{name}: nonfinite state')
    margin = np.minimum(q-h.bounds[:, 0], h.bounds[:, 1]-q)
    require(margin.min() >= 0, f'{name}: joint limit error at frame, hinge {np.unravel_index(margin.argmin(), q.shape)}')
    R, p = M[:, 0, :3, :3], M[:, 0, :3, 3]
    require(np.max(abs(R[0].T @ R[0]-np.eye(3))) < 1e-7 and np.linalg.det(R[0]) > 0
            and np.max(abs(M[:, 0, 3]-[0, 0, 0, 1])) < 1e-9, f'{name}: invalid wrist')
    dp = np.linalg.norm(p-p[0], axis=1).max()
    dr = np.linalg.norm(R-R[0], axis=(1, 2)).max()
    require(dp < 1e-9 and dr < 1e-9, f'{name}: wrist moved (max {dp*1000:g} mm, rotation matrix delta {dr:g})')
    expected = np.array([h.fk(angles, M[0, 0]) for angles in q])
    err = np.max(abs(expected-M), axis=(1, 2, 3))
    require(err.max() < 1e-7, f'{name}: FK mismatch at frame {err.argmax()}')
    excursion = np.rad2deg(np.ptp(q, axis=0))
    require(excursion.max() > 1, f'{name}: no finger articulation above one degree')
    delta = np.abs(np.diff(q, axis=0))
    return dict(wrist_max_translation_mm=float(dp*1000),
                wrist_max_rotation_deg=float(np.degrees(2*np.arcsin(dr/np.sqrt(8)))),
                max_fk_error=float(err.max()), joint_limit_margin_rad=float(margin.min()),
                hinges_moving_over_1deg=int((excursion > 1).sum()),
                hinge_excursion_deg=excursion.round(4).tolist(),
                peak_joint_speed_rad_s=float(delta.max()*FPS))


def triangle_box(V, F, half):
    """Strict triangle / open cubie box overlap in the cubie's own axes."""
    if np.any(V.min(0) >= half) or np.any(V.max(0) <= -half):
        return False
    X = V[F]
    X = X[((X.min(1) < half) & (X.max(1) > -half)).all(1)]
    if not len(X):
        return False
    E = X[:, [1, 2, 0]]-X
    axes = np.cross(E[:, :, None], np.eye(3)).reshape(-1, 9, 3)
    axes = np.concatenate((axes, np.cross(E[:, :1], E[:, 1:2])), axis=1)
    radius = half * np.abs(axes).sum(2)
    values = axes @ X.transpose(0, 2, 1)
    return bool((((values.max(2) > -radius) & (values.min(2) < radius))
                 | (radius == 0)).all(1).any())


def cube_contacts(surfaces, P, R, hard_min):
    """Full pitch OBBs, including seams. Report vertex depth in the box max norm."""
    half = PITCH/2
    ext = half * np.abs(R).sum(2)
    lower, upper = P-ext, P+ext
    hits = []
    for s in surfaces:
        gaps = np.maximum(lower-s.hi, s.lo-upper).max(1)
        for k in np.argsort(gaps):
            # A positive world AABB gap bounds the OBB max-norm gap below
            # after division by sqrt(3). Never prune potential intersections.
            if gaps[k] > (0 if s.soft else np.sqrt(3)*max(0, hard_min)):
                break
            local = (s.V-P[k]) @ R[k]
            gap = float(np.abs(local).max(1).min()-half)
            if not s.soft:
                hard_min = min(hard_min, gap)
            if gap < 0 or (gaps[k] < 0 and triangle_box(local, s.F, half)):
                hits.append((s.link, s.soft, int(k), max(0., -gap)))
    return hard_min, hits


def check_puzzle(scene, data):
    """Match rendered pieces to the logged layer angles and discrete commits."""
    from puzzle import plan, turn, commit, HOME, IDENTITY
    moves, _, first, period, home, P, Q, grid = plan(scene)
    trace = data['trace']
    require(trace.ndim == 3 and len(trace) == 4*len(moves) and trace.shape[2] == 6
            and np.isfinite(trace).all(), 'invalid trace')
    sub, rem = divmod(trace.shape[1]-1, period)
    require(sub > 0 and rem == 0, 'non-integral substeps per frame')
    require(np.max(abs(trace[len(moves):2*len(moves), :, 0])) == 0., 'frictionless controls moved')
    require(data['p'].shape == (FRAMES, 26, 3) and data['Q'].shape == (FRAMES, 26, 3, 3),
            'invalid puzzle dimensions')
    jobs = []
    j = 0
    for frame in range(FRAMES):
        t = frame-first-j*period
        if j < len(moves) and t == period:
            require(abs(trace[j, -1, 0]-split(moves[j])[1]*np.pi/2) < .005
                    and abs(trace[j, -1, 1]) < .15, f'unsettled move {j}')
            P, Q, grid = commit(P, Q, grid, moves[j])
            j += 1
            t = 0
        if j < len(moves) and t >= 0:
            sample = trace[j, t*sub]
            p, q = turn(P, Q, moves[j], sample[0])
            jobs.append((j, moves[j][0], t*sub))
        else:
            p, q = P, Q
            jobs.append((None, None, None))
        require(np.allclose(p*PITCH, data['p'][frame], rtol=0, atol=1e-8)
                and np.allclose(q, data['Q'][frame], rtol=0, atol=1e-6),
                f'cubie/trace mismatch at frame {frame}')
    require(j == len(moves) and np.array_equal(P, HOME) and np.array_equal(Q, IDENTITY)
            and np.array_equal(grid, home), 'puzzle did not finish solved')
    return jobs


# Ordered as lead and helper, independent of the controller. Indices are
# distal bodies in the Sharpa Wave XML, not finger ordinal numbers.
NAMES = {5: 'thumb', 9: 'index', 13: 'middle', 17: 'ring', 22: 'pinky'}
TARGETS = {
    'solo': {'R': ('right', (9, 13)), 'U': ('right', (22, 17))},
    'duo': {'R': ('right', (9, 13)), 'U': ('left', (9, 13))},
}


def check_geometry(scene, data, jobs):
    """Audit every saved pose against actual cubies, or static boxes in preflight."""
    targets = TARGETS[scene]
    hands, motion = {}, {}
    for side in sorted({v[0] for v in targets.values()}):
        h = Wave(side)
        motion[side] = check_motion(h, data[side+'_q'], data[side])
        meshes = load_meshes(h)
        hands[side] = meshes, eligible_pairs(h, meshes), {}
    hard, separation = np.inf, np.inf
    depth = off = gap_error = 0.
    error = []
    moves = PLANS[scene][0].split()
    contacts = np.zeros((FRAMES, 2), dtype=bool)
    moves_at_frame = np.full(FRAMES, -1)
    for frame, (j, face, step) in enumerate(jobs):
        P, R = data['p'][frame], data['Q'][frame]
        S = {}
        active, links = targets.get(face, (None, ()))
        if j is not None:
            moves_at_frame[frame] = j
            normal = split(face)[0]
        for side, (meshes, mask, cache) in hands.items():
            M = data[side][frame]
            S[side] = surfaces = [Surface(mesh, M) for mesh in meshes]
            keys = [m.tobytes() for m in M]
            _, intersections = pair_check(surfaces, surfaces, mask, cache, keys)
            if intersections:
                error.append(f'{frame}: {side} self intersection {intersections}')
            hard, hits = cube_contacts(surfaces, P, R, hard)
            for link, soft, k, d in hits:
                if side == active and soft and link in links and P[k] @ normal > PITCH*.99:
                    depth = max(depth, d)
                    contacts[frame, links.index(link)] |= d > 0
                    if d >= .001:
                        error.append(f'{frame}: {side} {link} pad depth {1000*d:g} mm')
                else:
                    off = max(off, d)
                    error.append(f'{frame}: unexpected {side} link {link}, cubie {k}, depth {1000*d:g} mm')
            if side == active:
                for surface in surfaces:
                    if not surface.soft or surface.link not in links:
                        continue
                    digit = links.index(surface.link)
                    gap = float((surface.V @ normal).min()-HALF)
                    if gap <= -.001:
                        error.append(f'{frame}: excessive compression at {surface.link}')
                    if (gap < 0) != contacts[frame, digit]:
                        error.append(f'{frame}: contact misses target face at {surface.link}')
                    if step is not None:
                        reference = data['tactile'][j, step, digit, 2]
                        gap_error = max(gap_error, abs(float(reference)-gap))
                        loaded = data['forces'][j, step, digit, 1] > 0
                        if loaded != contacts[frame, digit]:
                            error.append(f'{frame}: load/contact mismatch at {surface.link}')
        if scene == 'duo':
            gap, hits = pair_check(S['right'], S['left'])
            separation = min(separation, gap)
            if hits:
                error.append(f'{frame}: hand-hand intersection {hits}')
    per_move = []
    for j, move in enumerate(moves):
        side, links = targets[move[0]]
        active = contacts[moves_at_frame == j]
        n = int(active.all(1).sum())
        per_move.append(dict(move=move, hand=side, digits=[NAMES[k] for k in links],
                             frames_by_digit=active.sum(0).tolist(), both_frames=n))
        if not n:
            error.append(f'{j} {move}: no simultaneous two-pad contact')
    require(hard > 0 and gap_error < 1e-7 and not error,
            f'hard clearance {1000*hard:g} mm, max gap mismatch {gap_error*1000:g} mm, '
            f'{len(error)} geometry errors {error[:20]}')
    audit = dict(scene=scene, frames=FRAMES, fk_verified=True, fixed_wrists=True,
                 joint_limits_checked=True, hands=motion, hard_min_clearance_mm=1000*hard,
                 pad_max_compression_mm=1000*depth, off_target_max_penetration_mm=1000*off,
                 contact_frames=int(contacts.any(1).sum()), two_pad_frames=int(contacts.all(1).sum()),
                 contact_frames_by_move=[m['both_frames'] for m in per_move],
                 contact_details=per_move, self_intersection_frames=0,
                 scope='Saved frames only. Depth and clearance use visual vertices and full-pitch cubie boxes. Link checks test proper triangle crossings, excluding same-body, direct parent and MJCF-excluded pairs. No continuous collision test.')
    if scene == 'duo':
        audit.update(hand_pair_aabb_min_gap_mm=1000*separation, hand_pair_intersection_frames=0)
    if 'trace' in data:
        audit.update(max_tactile_gap_error_mm=1000*gap_error, load_contact_match=True)
    return audit


def preflight(scene, path):
    """Check candidate FK without claiming to verify a turn or applying forces."""
    from puzzle import HOME, IDENTITY
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    data['p'] = np.repeat((HOME*PITCH)[None], FRAMES, axis=0)
    data['Q'] = np.repeat(IDENTITY[None], FRAMES, axis=0)
    moves, first, period = PLANS[scene]
    moves = moves.split()
    jobs = []
    for frame in range(FRAMES):
        j = (frame-first)//period
        jobs.append((j, moves[j][0], None) if 0 <= j < len(moves) else (None, None, None))
    return dict(preflight_static_cube_only=True, **check_geometry(scene, data, jobs))


def fixture_audit(scene, data):
    """Conservative envelopes for render.py's two clamping jaws, stop and base."""
    from puzzle import rotate
    A = rotate([0, 1, 0], -np.pi/4)
    seat = np.array([
        [-39.25, 0, -12, 15.5, 46, 33], [-12, 0, -39.25, 33, 46, 15.5],
        [-37.5, 0, -37.5, 17, 44, 17], [-16, 32.75, -16, 18, 2.5, 18],
        [-23, 36, -23, 32, 4, 32], [-38, 28, -38, 12, 19, 12]])
    # One lower bound per pose and mesh, by projecting the entire triangle
    # soup onto each box axis. No vertex sampling approximation to the bound.
    floor = jaw = base = np.inf
    intervals = {}
    for side in ['right', 'left']:
        if side not in data:
            continue
        span = np.full(FRAMES, np.inf)
        for i, local, path, _ in Wave(side).vis:
            v = transform(np.unique(stl(path), axis=0), local)
            poses, inv = np.unique(data[side][:, i].reshape(FRAMES, 16), axis=0, return_inverse=True)
            projection = []
            for raw in poses:
                xyz = transform(v, raw.reshape(4, 4))*1000
                lo, hi = xyz.min(0), xyz.max(0)
                dist = np.maximum(lo-seat[:, :3], seat[:, :3]-hi) - seat[:, 3:]/2
                jaw = min(jaw, dist.max(1).min())
                world = xyz @ A.T
                lo, hi = world.min(0), world.max(0)
                floor = min(floor, lo[2]+134)
                base = min(base, max(lo[0]-43, -43-hi[0], lo[1]-43, -43-hi[1], lo[2]+52.5))
                projection.append(lo[0] if side == 'right' else -hi[0])
            span = np.minimum(span, np.asarray(projection)[inv.reshape(-1)])
        intervals[side] = span
    require(min(floor, jaw, base) > 0, f'fixture bounds overlap: floor {floor}, seat {jaw}, base {base}')
    result = dict(min_hand_above_floor_mm=float(floor), seat_gap_bound_mm=float(jaw),
                  base_gap_bound_mm=float(base))
    if scene == 'duo':
        gap = float((intervals['right']+intervals['left']).min())
        require(gap > 0, f'no separating plane between hands, gap {gap}')
        result['hand_pair_projected_gap_mm'] = gap
    return result


def check_forces(scene, data, metrics):
    """Check every logged substep, including frictionless and single-pad controls."""
    moves, first, period = PLANS[scene]
    m = len(moves.split())
    T, D, F = [data[key].astype(float) for key in ('trace', 'tactile', 'forces')]
    require(metrics['scene'] == scene and metrics['known_inverse'] == moves.split() and
            metrics['first'] == first and metrics['period'] == period, 'metrics/scene mismatch')
    require(D.shape == (m,T.shape[1],2,3) and F.shape == (4*m,T.shape[1],2,2)
            and np.isfinite(D).all() and np.isfinite(F).all(), 'invalid tactile/force data')
    dt = period/(FPS*(T.shape[1]-1))
    require(abs(metrics['dt_seconds']-dt) < 1e-12, 'invalid substep duration')
    loads = np.maximum(0., -D[...,2]*metrics['pad_stiffness_N_m'])
    expected = np.tile(loads, (4,1,1))
    expected[2*m:3*m,:,1] = 0
    expected[3*m:,:,0] = 0
    tau, normal = F[...,0], F[...,1]
    require(np.allclose(expected, normal, rtol=2e-6, atol=1e-8) and np.all(normal >= 0),
            'inconsistent normal forces or incorrect control groups')
    require(np.allclose(F.sum(2), T[:,:,2:4], atol=2e-7, rtol=1e-6), 'incorrect force/torque totals')
    require(np.allclose(T[:m,:,4:], D[:,:,0][:,:,[0,2]], atol=1e-8, rtol=1e-6),
            'recorded drive/gap mismatch')
    radius = np.tile(D[...,1], (4,1,1))
    require(np.all(radius > 0) and np.all(abs(tau) <= normal*radius*metrics['friction']+1e-7)
            and not np.any(tau[normal == 0]) and not np.any(tau[m:2*m]),
            'friction or zero-load torque mismatch')
    theta, omega = T[:,:,0], T[:,:,1]
    resistance = metrics['detent_Nm']*np.sin(4*theta[:,:-1])+metrics['damping_Nms']*omega[:,:-1]
    residual = np.diff(omega,axis=1)*metrics['inertia_kg_m2']/dt+resistance-T[:,1:,2]
    require(np.max(abs(residual)) < 2e-7 and np.max(abs(np.diff(theta,axis=1)-dt*omega[:,1:])) < 2e-7,
            'trace violates the reduced bearing update')
    power = tau[:m]*omega[:m,:,None]
    work = power[:,1:].sum(1)*dt
    positive = np.maximum(power[:,1:],0).sum(1)
    require(np.all(work > 0) and np.all(positive > 0), 'missing net work by a finger')
    shares = positive/positive.sum(1,keepdims=True)
    both = (power > 0).all(2).sum(1)
    require(shares.min() > .15 and np.all(both > 0), 'insufficient paired contribution')
    return dict(substeps_per_frame=(T.shape[1]-1)//period, force_controls_verified=True,
                min_per_digit_positive_work_share=float(shares.min()),
                simultaneous_positive_power_seconds=(both*dt).tolist(),
                max_bearing_residual_Nm=float(abs(residual).max()))


def main(scene, out):
    require(scene in TARGETS, 'select solo or duo')
    state = out / 'state.npz'
    with np.load(state, allow_pickle=False) as archive:
        data = dict(archive)
    metrics = json.loads((out / 'metrics.json').read_text())
    jobs = check_puzzle(scene, data)
    forces = check_forces(scene, data, metrics)
    audit = check_geometry(scene, data, jobs)
    audit.update(fixture_audit(scene, data))
    audit.update(forces, puzzle_trace_verified=True, state_sha256=hashlib.sha256(state.read_bytes()).hexdigest())
    audit['scope'] += (' Fixture checks cover moving hand meshes against the floor, seat and central pedestal envelopes. '
                       'Wrist posts, cables and fasteners are not individually checked. '
                       'Negative AABB gaps indicate overlapping bounds only. The projected gap uses the tilted stage x-axis.')
    report = json.dumps(audit, indent=2, allow_nan=False)
    (out / 'geometry.json').write_text(report+'\n')
    print(report)


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
