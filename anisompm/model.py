"""AnisoMPM constitutive and damage laws, evaluated in a material frame.

F contains the reference directors as its initial columns. A proper right
rotation of the material basis costs nothing in the isotropic matrix term.
"""
import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.struct
class Material:
    mu: float
    lam: float
    k1: float
    k2: float
    alpha1: float
    alpha2: float
    eta: float
    sigc: float
    residual: float
    mass: float
    volume: float
    law: int


@wp.func
def eye():
    return wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@wp.func
def col(a: wp.mat33, i: int):
    return wp.vec3(a[0, i], a[1, i], a[2, i])


@wp.func
def cols(x: wp.vec3, y: wp.vec3, z: wp.vec3):
    return wp.mat33(x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2])


@wp.func
def positive(x: wp.vec3):
    return wp.vec3(wp.max(x[0], 0.0), wp.max(x[1], 0.0), wp.max(x[2], 0.0))


@wp.func
def signed_qr(f: wp.mat33):
    # Choose a right-handed frame, with r11 and r22 non-negative.
    x = col(f, 0)
    y = col(f, 1)
    z = col(f, 2)
    u = wp.normalize(x)
    if wp.length_sq(x) < 1.0e-18:
        u = wp.vec3(1.0, 0.0, 0.0)
    n = wp.cross(u, y)
    if wp.length_sq(n) < 1.0e-18:
        n = wp.cross(u, wp.vec3(0.0, 0.0, 1.0))
        if wp.length_sq(n) < 1.0e-18:
            n = wp.cross(u, wp.vec3(1.0, 0.0, 0.0))
    w = wp.normalize(n)
    v = wp.cross(w, u)
    r = wp.mat33(
        wp.dot(x, u),
        wp.dot(y, u),
        wp.dot(z, u),
        0.0,
        wp.dot(y, v),
        wp.dot(z, v),
        0.0,
        0.0,
        wp.dot(z, w),
    )
    return cols(u, v, w), r


@wp.func
def degradation(d: float, r: float):
    return r + (1.0 - r) * (1.0 - d) * (1.0 - d)


@wp.func
def tau_qr(f: wp.mat33, m: Material, d: float):
    # The additional QR model in the released citrus scene.
    q, r = signed_qr(f)
    g = degradation(d, m.residual)
    j = r[0, 0] * r[1, 1] * r[2, 2]
    pressure = m.lam * (j - 1.0) * j
    if j >= 1.0:
        pressure *= g
    t = g * m.mu * (r * wp.transpose(r))
    # Replacing diag(R) with diag(R)-1 in dW/dR affects the diagonal
    # of the upper triangle of dW/dR R^T only.
    k0 = m.mu * g
    if m.alpha1 < 0.0:
        k0 = m.mu
    t[0, 0] += pressure - k0 * r[0, 0] + (k0 - g * m.mu) * r[0, 0] * r[0, 0]
    t[1, 1] += pressure - g * m.mu * r[1, 1]
    t[2, 2] += pressure - g * m.mu * r[2, 2]
    return q * t * wp.transpose(q)


@wp.func
def kirchhoff(f: wp.mat33, m: Material, d: float):
    if m.law == 1:
        return tau_qr(f, m, d)
    # P F^T = Q sym_upper((dPsi/dR) R^T) Q^T. For the section 5
    # energy this simplifies exactly to the expression below. No inverse,
    # division by signed volume or singular-value clamp is needed.
    j = wp.determinant(f)
    g = degradation(d, m.residual)
    a = m.mu * g
    p = m.lam * (j - 1.0) * j
    if j >= 1.0:
        p *= g
    t = a * (f * wp.transpose(f)) + (p - a * j) * eye()
    x = col(f, 0)
    l = wp.length(x)
    if m.k1 > 0.0 and l > 1.0e-12:
        t += (m.k1 * (l - 1.0) / l) * wp.outer(x, x)
    y = col(f, 1)
    s = wp.length(y)
    if m.k2 > 0.0 and s > 1.0e-12:
        t += (m.k2 * (s - 1.0) / s) * wp.outer(y, y)
    return t


@wp.func
def rotate_diagonal(q: wp.mat33, v: wp.vec3):
    x = col(q, 0)
    y = col(q, 1)
    z = col(q, 2)
    return v[0] * wp.outer(x, x) + v[1] * wp.outer(y, y) + v[2] * wp.outer(z, z)


@wp.func
def criterion(f: wp.mat33, m: Material):
    # R_polar = U V^T. In the co-rotated material frame the undegraded
    # matrix Cauchy stress has eigenvectors V for stable Neo-Hookean.
    # The tensile spectral projection commutes with this rotation.
    j = wp.determinant(f)
    inv_j = 1.0 / wp.max(j, 1.0e-7)
    u = wp.mat33()
    s = wp.vec3()
    v = wp.mat33()
    wp.svd3(f, u, s, v)
    eig = (m.mu * inv_j) * wp.cw_mul(s, s) + (m.lam * (j - 1.0) - m.mu) * wp.vec3(1.0)
    pos = rotate_diagonal(v, positive(eig))
    if m.law == 1:
        sig = inv_j * tau_qr(f, m, 0.0)
        q = wp.mat33()
        b = wp.vec3()
        wp.eig3(sig, q, b)
        pos = rotate_diagonal(v * wp.transpose(u) * q, positive(b))
    # A=diag(1+alpha1,1+alpha2,1) in this frame.
    a = 1.0 + m.alpha1
    b2 = 1.0 + m.alpha2
    aa = a * pos[0, 0]
    bb = b2 * pos[1, 1]
    c = pos[2, 2]
    val = (
        aa * aa
        + bb * bb
        + c * c
        + 2.0
        * (a * b2 * pos[0, 1] * pos[0, 1] + a * pos[0, 2] * pos[0, 2] + b2 * pos[1, 2] * pos[1, 2])
    )
    return val / (m.sigc * m.sigc)


@wp.func
def evolve(d: float, h: float, phi: float, lap: float, dt_eta: float, zeta: float, history: int):
    drive = zeta * wp.max(0.0, phi - 1.0)
    if history == 1:
        drive = wp.max(drive, h)
    increment = dt_eta * wp.max((1.0 - d) * drive - d + lap, 0.0)
    return wp.min(1.0, d + increment), drive
