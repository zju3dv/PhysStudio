"""Unit checks for press geometry and the production Warp projection kernels."""

import unittest

import numpy as np

from .cases import PRESETS, can_geometry, copper_geometry, stroke


class GeometryTests(unittest.TestCase):
    def test_can_closed_circumference(self):
        points, edges, layers = can_geometry()
        self.assertEqual((len(points), layers), (3468, 51))
        np.testing.assert_array_equal(np.bincount(edges.ravel()), np.full(68, 2))
        np.testing.assert_array_equal(edges[-1], [67, 0])

    def test_copper_shared_walls(self):
        points, edges, layers = copper_geometry()
        self.assertEqual((len(points), layers), (4539, 17))
        self.assertEqual(len(np.unique(np.sort(edges, axis=1), axis=0)), len(edges))
        self.assertEqual(np.bincount(edges.ravel()).max(), 3)
        self.assertAlmostEqual(np.ptp(points[:, 1]), 1.47, delta=0.01)

    def test_stroke(self):
        for scene, gap in (("can", 0.61), ("copper", 0.90), ("porcelain", 0.365)):
            with self.subTest(scene=scene):
                schedule = stroke(PRESETS[scene])
                self.assertEqual(len(schedule), 180)
                self.assertAlmostEqual(schedule.min(), gap)
                self.assertAlmostEqual(schedule[0], schedule[-1], delta=1e-4)
                self.assertTrue(np.all(np.diff(schedule[: schedule.argmin() + 1]) <= 0))
                self.assertTrue(np.all(np.diff(schedule[schedule.argmin() :]) >= 0))


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp

        wp.init()
        wp.set_device("cuda:0")

    def test_stretch_preserves_centroid(self):
        import warp as wp

        from .warp_shell import stretch

        points = wp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=wp.vec3)
        edge = wp.array([[0, 1]], dtype=wp.vec2i)
        rest = wp.array([1.0], dtype=float)
        multiplier = wp.zeros(1, dtype=float)
        wp.launch(stretch, 1, [points, edge, rest, multiplier, 0, 0.0])
        np.testing.assert_allclose(points.numpy(), [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]])
        np.testing.assert_allclose(multiplier.numpy(), [-0.5])

    def test_cohesion_threshold_and_irreversibility(self):
        import warp as wp

        from .warp_materials import cohesive

        # Axial forces below and at threshold, then an over-limit bending moment.
        forces = np.zeros((3, 6), np.float32)
        forces[:, 0] = [0.5, 1.0, 0.0]
        forces[2, 3] = 0.1
        wrench = wp.array(forces, dtype=float)
        failed = wp.zeros(3, dtype=int)
        ratio = wp.zeros(3, dtype=float)
        limit = wp.array([1.0, 1.0, 1.0], dtype=float)
        wp.launch(cohesive, 3, [wrench, limit, failed, ratio])
        np.testing.assert_allclose(ratio.numpy(), [0.5, 1.0, np.sqrt(1.1)], atol=1e-6)
        np.testing.assert_array_equal(failed.numpy(), [0, 0, 1])
        wrench.zero_()
        wp.launch(cohesive, 3, [wrench, limit, failed, ratio])
        np.testing.assert_array_equal(failed.numpy(), [0, 0, 1])

    def test_die_limits_and_radial_clearance(self):
        import warp as wp

        from .warp_materials import solve_die

        # A floor overlap, a ram overlap, and one vertex beyond the ram radius.
        local = wp.array(
            [[0.0, 0.0, -0.1], [0.0, 0.0, 1.2], [3.0, 0.0, 1.2]], dtype=wp.vec3
        )
        offsets = wp.array([0, 1, 2, 3], dtype=int)
        origins = np.zeros((3, 7), np.float32)
        origins[:, 6] = 1
        pose = wp.array(origins, dtype=float)
        shift = wp.zeros(3, dtype=float)
        wp.launch(solve_die, 3, [local, offsets, pose, 1.0, shift])
        np.testing.assert_allclose(shift.numpy(), [0.1, -0.2, 0.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
