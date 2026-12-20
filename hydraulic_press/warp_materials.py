"""CUDA kernels for cohesive failure and the rigid unilateral contact pass."""

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})
A = wp.array(dtype=float)


@wp.kernel
def cohesive(
    wrench: wp.array2d(dtype=float), limit: A, failed: wp.array(dtype=int), ratio: A
):
    i = wp.tid()
    q = float(0.0)
    for j in range(3):
        q += wrench[i, j] * wrench[i, j] + 110.0 * wrench[i, j + 3] * wrench[i, j + 3]
    ratio[i] = wp.sqrt(q) / limit[i]
    if ratio[i] > 1.0:
        failed[i] = 1


@wp.kernel
def solve_die(
    local: wp.array(dtype=wp.vec3),
    offsets: wp.array(dtype=int),
    pose: wp.array2d(dtype=float),
    gap: float,
    corrections: A,
):
    i = wp.tid()
    p = wp.vec3(pose[i, 0], pose[i, 1], pose[i, 2])
    rot = wp.quat(pose[i, 3], pose[i, 4], pose[i, 5], pose[i, 6])
    lower = float(-99.0)
    upper = float(99.0)
    for j in range(offsets[i], offsets[i + 1]):
        q = p + wp.quat_rotate(rot, local[j])
        lower = wp.max(lower, -q[2])
        if q[0] * q[0] + q[1] * q[1] < 4.4521:
            upper = wp.min(upper, gap - q[2])
    dz = wp.clamp(0.0, lower, upper)
    if upper < lower:
        dz = 0.5 * (lower + upper)
    corrections[i] = dz


class Cohesion:
    """Keep the original bond ordering while PyBullet removes broken joints."""

    def __init__(self, bonds, verts, counts):
        wp.init()
        wp.set_device("cuda:0")
        self.keys = list(bonds)
        self.limit = wp.array([bonds[key][1] for key in self.keys], dtype=float)
        self.active = np.ones(len(bonds), bool)
        self.fail = wp.zeros(len(bonds), dtype=int)
        self.w = wp.zeros((len(bonds), 6), dtype=float)
        self.ratio = wp.zeros(len(bonds), dtype=float)
        self.vertices = wp.array(verts, dtype=wp.vec3)
        self.indices = wp.array(np.r_[0, np.cumsum(counts) * 2], dtype=int)
        self.dz = wp.zeros(len(counts), dtype=float)
        self.maxratio = np.zeros(len(bonds))
        self.breakstep = np.full(len(bonds), -1)

    def test(self, api, bonds, step):
        if not bonds:
            return []
        w = np.zeros((len(self.keys), 6), "f")
        for i in np.flatnonzero(self.active):
            w[i] = api.getConstraintState(bonds[self.keys[i]][0])
        self.w.assign(w)
        wp.launch(cohesive, len(w), [self.w, self.limit, self.fail, self.ratio])
        self.maxratio = np.maximum(self.maxratio, self.ratio.numpy())
        gone = np.flatnonzero(self.active & (self.fail.numpy() > 0))
        self.breakstep[gone] = step
        self.active[gone] = False
        return [self.keys[i] for i in gone]

    def contact(self, api, ids, gap):
        p = np.array(
            [np.concatenate(api.getBasePositionAndOrientation(a)) for a in ids], "f"
        )
        pos = wp.array(p, dtype=float)
        wp.launch(
            solve_die, len(ids), [self.vertices, self.indices, pos, float(gap), self.dz]
        )
        for i, d in enumerate(self.dz.numpy()):
            if abs(d) < 1.0e-6:
                continue
            a = ids[i]
            v, w = api.getBaseVelocity(a)
            p[i, 2] += d
            api.resetBasePositionAndOrientation(a, p[i, :3], p[i, 3:])
            api.resetBaseVelocity(a, v, w)
