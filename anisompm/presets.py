"""Physics presets in the coordinate frame of the three scenes.

Local world positions have the original scene offset subtracted. The
sampling grid is translated by the same offset when building the lattice.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Solid:
    young: float
    nu: float
    rho: float
    strain: float
    eta: float
    residual: float
    alpha1: float = -1.0
    alpha2: float = 0.0
    gamma1: float = 10.0
    gamma2: float = 0.0
    law: int = 0
    scale: float = 1.0

    def params(self, volume):
        mu = self.young / (2 * (1 + self.nu))
        lam = mu * 2 * self.nu / (1 - 2 * self.nu)
        e = self.strain
        delta = (1.0 + e) ** 3 - 1.0
        # The authors calibrate sigma_c using the non-degraded isotropic
        # energy of a uniform test stretch, removing extra fiber stiffness.
        energy = (
            1.5 * mu * e * e if self.law else mu * (1.5 * ((1 + e) ** 2 - 1.0) - delta)
        ) + 0.5 * lam * delta**2
        return dict(
            mu=mu,
            lam=lam,
            k1=self.gamma1 * mu,
            k2=self.gamma2 * mu,
            alpha1=self.alpha1,
            alpha2=self.alpha2,
            eta=self.eta,
            sigc=energy * self.scale if e > 0 else 0.0,
            residual=self.residual,
            mass=self.rho * volume,
            volume=volume,
            law=self.law,
        )


@dataclass
class Shot:
    name: str
    materials: list
    lower: tuple
    upper: tuple
    dt_max: float
    gravity: float
    floor: float
    friction: float
    t_grip: float
    grip_radius: float
    speed: float
    duration: float
    lift: float = 1.0
    stop: float = 100.0
    bias: tuple = (0.0, 0.0, 0.0)
    right: tuple = (0.12, 0.0, -0.12, 0.19)
    history: int = 1
    zeta: float = 1.0
    length: float = 0.5
    cubic: int = 0
    dx_scale: float = 1.0
    min_mass: float = 1.0e-9
    dx: float = 0.0
    mode: str = "default"
    seed: int = 2020
    t0: float = 0.0
    fps: float = 24.0
    stepper: str = "explicit"


SCENE_ID = {"pork": 3, "meat": 0, "orange": 1}


def preset(name):
    if name == "meat":
        return Shot(
            name,
            [Solid(5000, 0.45, 500, 0.20, 0.45, 0.10)],
            (-0.08, -0.09, -0.42),
            (1.65, 0.70, 0.42),
            0.0005,
            -9.8,
            0.0,
            0.2,
            0.5,
            0.10,
            0.5 / 3.0,
            3.0,
        )
    if name == "orange":
        return Shot(
            name,
            [
                Solid(10000, 0.4, 500, 0.15, 0.01, 0.001, gamma1=0.0, law=1),
                Solid(50000, 0.4, 500, 0.0, 0.1, 0.005, alpha1=0.0, gamma1=0.0, law=1),
            ],
            (-0.78, -0.14, -0.40),
            (0.46, 0.19, 0.40),
            0.001,
            -9.8,
            -0.016,
            1.0,
            0.0,
            0.05,
            0.10,
            80.0 / 24.0,
            dx=0.00768,
        )
    if name == "pork":
        return Shot(
            name,
            [Solid(200, 0.25, 2.0, 0.21, 0.10, 0.01, -1.0, -1.0, 10.0, 10.0)],
            (-0.31, -0.21, -0.31),
            (0.62, 0.86, 0.62),
            0.00025,
            -3.0,
            -0.1,
            0.0,
            6.0,
            0.05,
            0.05,
            16.0,
        )
    raise ValueError(name)


def control(shot, t):
    """Collider frames for rendering and acceptance measurements."""
    a = np.clip(t - shot.t_grip, 0.0, shot.stop)
    if shot.name == "meat":
        return np.array(
            [
                [0.37, 0.03, -0.02],
                [0.82, 0.04, -0.05]
                + np.asarray(shot.bias)
                + a * shot.speed * np.array([1.0, shot.lift, 0.0]),
            ]
        )
    if shot.name == "pork":
        return np.array(
            [
                [-0.135, 0.198, -0.135]
                + np.asarray(shot.bias)
                + a * shot.speed * np.array([1.0, shot.lift, 1.0])
            ]
        )
    if shot.name == "orange":
        points = np.array(
            [
                [-0.08 - a * shot.speed, 0, -0.20],
                [-0.19 - a * shot.speed, 0, -0.12],
                [-0.22 - a * shot.speed, 0, 0.01],
                [shot.right[0], 0.0, shot.right[1]],
                [shot.right[2], 0.0, shot.right[3]],
            ]
        )
        points[:3] += shot.bias
        return points
    raise ValueError(shot.name)


def frame_matrix(name, x, mode):
    basis = np.zeros((len(x), 3, 3), dtype="f")
    if name == "pork":
        basis[:, :, 0] = [1, 0, 0]
        basis[:, :, 1] = [0, 0, 1]
        if mode == "transverse":
            basis[:, :, 0] = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
            basis[:, :, 1] = [0, 1, 0]
    elif name == "meat":
        v = np.array([0.9487, 0, -0.3156])
        basis[:, :, 0] = v / np.linalg.norm(v)
        basis[:, :, 1] = [0, 1, 0]
    else:
        radial = x.copy()
        radial[:, 1] = 0
        radial[np.linalg.norm(radial, axis=1) < 1.0e-10] = [1.0, 0.0, 0.0]
        basis[:, :, 0] = radial / np.linalg.norm(radial, axis=1)[:, None]
        basis[:, :, 1] = [0, 1, 0]
    basis[:, :, 2] = np.cross(basis[:, :, 0], basis[:, :, 1])
    return basis


def morton(x, dx):
    u = np.floor((x - x.min(axis=0)) / dx).astype(np.uint32)

    def spread(v):
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    return np.argsort(
        spread(u[:, 0]) | (spread(u[:, 1]) << 1) | (spread(u[:, 2]) << 2), kind="stable"
    )


def load(name, settings):
    s = preset(name)
    if "materials" in settings:
        s.materials = [Solid(**values) for values in settings["materials"]]
    for key, val in settings.items():
        if key in ("materials", "name"):
            continue
        if key in vars(s):
            setattr(s, key, val)
        elif key in vars(s.materials[0]):
            setattr(s.materials[0], key, val)
        else:
            raise ValueError(key)
    if s.mode == "isotropic":
        for m in s.materials:
            m.alpha1 = m.alpha2 = m.gamma1 = m.gamma2 = 0.0
    elif s.mode == "transverse":
        s.materials[0].alpha2 = s.materials[0].gamma2 = 0.0
    elif s.mode == "elastic":
        for m in s.materials:
            m.strain = 0.0
    elif s.mode != "default":
        raise ValueError(s.mode)
    if s.stepper != "explicit":
        raise ValueError(s.stepper)
    return s
