"""Two independent affine bodies coupled to one another and to MPM.

The shaft is an analytic cylinder along rest +X, enclosed by the moving
polygonal bore at both ends. bore_r measures the distance to a flat. Treat
the retaining planes as extending across the entire end of the hub. A
circumscribed sample polygon makes this conservative if the hub tilts. This
proxy covers the journal and the two thrust stops. It does not model further
hull/blade collisions, so the geometry must leave room for the blade sweep.
The film and fluid meshes can share these positions. Contact forces on
fem.contact are fluid-only. Bearing reactions are reported separately.
"""
import numpy as np

from .fem import FEM


class MultiFEM(FEM):
    """Free rotor and hull, each with twelve DOFs in the joint IPC solve.

    Given a rest-space shaft midpoint, shaft and sleeve radii, and half the
    length of the sleeve, use the same center for both bodies at rest. All
    dynamic link forces derive from contact. Bearing stiffness is specified
    per ring in N/m and distributed over the polygonal samples.
    A positive impulse_tol in N s also requires the joint translational
    residual after particle refinement to satisfy that absolute tolerance.
    """
    _multibody = True

    def __init__(self, rest, faces, *, rotor_ids, axis, shaft_r, bore_r, half_length,
                 axial_gap, hull_mass, rotor_mass, collar_r=.010, hub_r=.012,
                 bearing_mu=.01, bearing_dhat=None, bearing_k=None, bearing_sides=12,
                 rigid_k=(1.e4, 1.e3), impulse_tol=0., **kwargs):
        if not 0 < shaft_r < bore_r < collar_r <= hub_r:
            raise ValueError("Expected increasing shaft, bore, collar and hub radii")
        if bearing_sides < 6 or bearing_sides != int(bearing_sides):
            raise ValueError("Use at least six equal sides for the bearing polygon")
        clearance = min(axial_gap, bore_r - shaft_r)
        if bearing_dhat is None:
            bearing_dhat = .6 * clearance
        if bearing_k is None:
            bearing_k = 3.e5
        k_hull, k_rotor = np.broadcast_to(rigid_k, (2,))
        values = [half_length, hull_mass, rotor_mass, bearing_dhat, bearing_k,
                  k_hull, k_rotor, clearance]
        if min(values) <= 0 or not np.isfinite(values).all() or bearing_mu < 0:
            raise ValueError("Invalid bearing geometry, mass, stiffness or friction")
        if impulse_tol < 0 or not np.isfinite(impulse_tol):
            raise ValueError("impulse_tol must be finite and nonnegative")
        self.impulse_tol = float(impulse_tol)
        super().__init__(rest, faces, rigid=True, rigid_k=k_hull, **kwargs)
        self.owner = np.zeros(len(self.rest), dtype=np.int32)
        self.owner[np.asarray(rotor_ids)] = 1
        if np.ptp(self.owner[self.faces], axis=1).any():
            raise ValueError("A triangle cannot span distinct bodies")
        for j, total in enumerate((hull_mass, rotor_mass)):
            ids = self.owner == j
            if np.count_nonzero(ids) < 4 or np.linalg.matrix_rank(
                    self.rest[ids] - self.rest[ids].mean(0)) < 3:
                raise ValueError("Each affine body needs four noncoplanar vertices")
            self.mass[ids] *= total / self.mass[ids].sum()
        self.rest_center, self.rotor_rest_center = [
            np.average(self.rest, axis=0, weights=self.mass * (self.owner == j))
            for j in range(2)]
        self.com = self.rest_center.copy()
        self.rotor_com = self.rotor_rest_center.copy()
        self.rotor_A = np.eye(3)
        self.axis = np.array(axis, dtype=float).reshape(3)
        self.bearing = np.array([*self.rotor_rest_center, *self.axis, k_rotor,
                                 shaft_r, bore_r / np.cos(np.pi / bearing_sides),
                                 half_length, axial_gap, bearing_mu, bearing_dhat,
                                 bearing_k / bearing_sides, bearing_sides, hub_r, self.impulse_tol],
                                dtype=float)
        if not np.isfinite(self.bearing).all():
            raise ValueError("Non-finite bearing settings")

    def _bearing_args(self):
        self._rotor_state = np.vstack((self.rotor_com, self.rotor_A.T)).astype(float, order='C')
        self._bearing_stats = np.zeros(18)
        return [self.owner, self.mass, self._rotor_state, self.bearing, self._bearing_stats]

    def step(self, px, pv, mass, h, nsub, xhat=None, *, loads=None):
        """Supply external forces on vertices in N. Spin is solved, never prescribed."""
        result = super().step(px, pv, mass, h, nsub, xhat, loads=loads)
        self.rotor_com = self._rotor_state[0].copy()
        self.rotor_A = self._rotor_state[1:].T.copy()
        b = self._bearing_stats.tolist()
        if self.impulse_tol > 0:
            result[-1]['converged'] &= result[-1]['momentum_error'] <= self.impulse_tol
        result[-1].update(
            radial_gap=b[0], axial_gap=b[1], bearing_n=b[2], bearing_pairs=int(b[3]),
            bearing_balance=b[4], bearing_ccd_cuts=int(b[5]),
            bearing_force=b[6:9], bearing_torque=b[9:12],
            hull_bearing_force=b[12:15], hull_bearing_torque=b[15:18],
            rotor_affine_error=float(np.linalg.norm(self.rotor_A.T @ self.rotor_A - np.eye(3))))
        return result
