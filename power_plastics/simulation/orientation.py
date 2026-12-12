"""Rotate the grid basis for the axisymmetric bowl to limit grid alignment.

Each substep solves in one fixed basis. Particles and their tensors return to
world coordinates between substeps. The grid is rebuilt from scratch each time.
"""
import math
import warp as wp
from . import solver


@wp.kernel
def change_basis(s: solver.State, q: wp.mat33):
    p = wp.tid()
    s.x[p] = q * s.x[p]
    s.v[p] = q * s.v[p]
    qt = wp.transpose(q)
    s.fe[p] = q * s.fe[p] * qt
    s.affine[p] = q * s.affine[p] * qt


class OrientedSimulator(solver.Simulator):
    def reserve(self, t, ss):
        # Bound simultaneous old/new sparse slots, in addition to the fixed
        # transport grid (~3.2 GB at ratio 8) and other solver storage.
        ot, os = self.capacity
        if t > ot or ss > os:
            workspace = 8 * (ot + max(ot, int(1.3 * t))) + 24 * (os + max(os, int(1.3 * ss)))
            if workspace > 7 * 1024**3:
                raise MemoryError("Sparse workspace guard")
        super().reserve(t, ss)

    def oriented_step(self, n, t):
        angle = (t * self.cfg["basis_step"]) % (math.pi / 2)
        a, b = math.cos(angle), math.sin(angle)
        q = wp.mat33(a, 0.0, b, 0.0, 1.0, 0.0, -b, 0.0, a)
        qt = wp.mat33(a, 0.0, -b, 0.0, 1.0, 0.0, b, 0.0, a)
        wp.launch(change_basis, n, inputs=[self.s, q])
        self.step(n, [[0.0, 50.0, 0.0], [0.0, 0.0, 0.0]])
        wp.launch(change_basis, n, inputs=[self.s, qt])
