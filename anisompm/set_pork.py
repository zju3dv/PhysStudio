"""Dongpo braise, two pairs of steel chopsticks, black ceramic and fresh rosemary."""
from .atelier import (
    A,
    Shader,
    UP,
    attribute,
    basis,
    box,
    create,
    food,
    lathe,
    light,
    look,
    mesh,
    np,
    path,
    pi,
    rod,
    simple,
    sin,
    smooth,
    strip,
    unit,
    world,
)
from .presets import control

R, F = basis(-167.0)
C = np.array([0.004, -0.130, 0.026])


def glaze(interior=False):
    s = Shader(
        "Split layer" if interior else "Red braise",
        rough=0.32,
        ior=1.417,
        coat=0.38,
        cr=0.141,
        sss=0.078,
        size=0.0047,
        rad=(1.0, 0.51, 0.34),
    )
    X = s.attr()
    x = s.warp(X, 8.0, (0.012, 0.061, 0.009), 3.0, 0.52)
    x = s.warp(x, 32.0, 0.019, 3.0, 0.52)
    a, y, b = s.xyz(x)
    broad = s.noise(s.scale(x, (7.0, 46.0, 8.0)), detail=3.0, rough=0.54)
    fine = s.noise(s.scale(x, (18.0, 193.0, 26.0)), detail=4.0, rough=0.63)
    speck = s.noise(x, 235.0, detail=3.0, rough=0.59)
    pores = s.noise(X, 488.0, detail=3.0, rough=0.59)
    large = s.noise(s.scale(x, (7.0, 17.0, 8.0)), detail=4.0)
    if not interior:
        # Bands of the skin, collagen, fat and braised muscle are in
        # material coordinates so an entire layer can peel away.
        t = s.map(y, -0.13, 0.177)
        bands = [
            (0.0, "#351712"),
            (0.071, "#25110d"),
            (0.16, "#42201b"),
            (0.205, "#612c20"),
            (0.265, "#3f1e19"),
            (0.33, "#703521"),
            (0.35, "#502117"),
            (0.408, "#381e15"),
            (0.44, "#4b261b"),
            (0.485, "#80462d"),
            (0.52, "#64412a"),
            (0.56, "#421b10"),
            (0.62, "#3d211e"),
            (0.662, "#603122"),
            (0.695, "#552d1d"),
            (0.76, "#311613"),
            (0.81, "#532316"),
            (0.862, "#7c3720"),
            (0.921, "#792712"),
            (1.0, "#612012"),
        ]
        layers = s.ramp(t, bands, "EASE")
        lightness = s.add(s.mad(fine, 1.85, -0.62), s.mad(speck, 0.66, s.mul(large, 0.67)))
        layers = s.mix(1.0, layers, lightness, "MULTIPLY")
        skin = s.ramp(
            s.mad(broad, 0.66, s.mul(fine, 0.34)),
            [
                (0.20, "#270f0a"),
                (0.369, "#43180f"),
                (0.515, "#521909"),
                (0.613, "#662412"),
                (0.744, "#a74717"),
                (0.84, "#ae4919"),
            ],
        )
        edge = s.map(y, 0.14, 0.166)
        col = s.mix(edge, layers, skin)
        lacquer = s.mad(large, 0.257, 0.18)
        s.surface(col, rough=s.mad(speck, 0.21, 0.16), cr=s.mad(broad, 0.12, 0.052), coat=lacquer)
        bump = s.bump(s.mad(fine, 0.41, s.mul(broad, 0.59)), 0.0046, 0.44)
        bump = s.bump(speck, 0.00186, 0.55, bump, coat=True)
        s.bump(pores, 0.00084, 0.42, bump)
    else:
        n = s.mad(fine, 0.38, s.mad(broad, 0.49, s.mul(speck, 0.13)))
        col = s.ramp(
            n,
            [
                (0.17, "#44170e"),
                (0.35, "#4a190e"),
                (0.455, "#56180a"),
                (0.541, "#591c0c"),
                (0.65, "#64240e"),
                (0.77, "#7b3418"),
                (0.96, "#964319"),
            ],
        )
        s.surface(
            col,
            rough=s.mad(broad, 0.20, 0.29),
            cr=0.185,
            coat=0.079,
            sss=0.34,
            size=0.011,
            spec=0.324,
            emit="#71302a",
            glow=0.135,
        )
        s.bump(s.mad(speck, 0.63, s.mul(fine, 0.37)), 0.0013, 0.33, coat=True)
    return s.mat


def bronze():
    s = Shader("Celadon black", rough=0.48, coat=0.044, cr=0.295, spec=0.144)
    x = s.tex()
    n = s.noise(x, 6.4, 4.2, 0.58)
    h = s.noise(x, 99.0, 3.2, 0.56)
    q = s.noise(x, 476.0, 2.7, 0.61)
    value = s.mad(n, 0.69, s.mad(h, 0.18, s.mul(q, 0.13)))
    tint = s.ramp(
        value,
        [
            (0.12, "#150f0c"),
            (0.36, "#27231c"),
            (0.477, "#352f29"),
            (0.61, "#3e352d"),
            (0.89, "#514338"),
        ],
    )
    r = s.vec("LENGTH", x)
    mid = s.map(r, 0.237, 0.434)
    ring = s.map(r, 0.631, 0.666)
    body = s.mix(mid, "#110d0a", tint)
    col = s.mix(ring, body, "#483526")
    s.surface(col, rough=s.mad(mid, 0.227, 0.261), cr=s.mad(mid, 0.28, 0.127))
    n = s.bump(h, 0.00088, 0.28)
    s.bump(q, 0.00047, 0.29, n)
    return s.mat


PROF = np.array(
    [
        [0.0, 0.0],
        [0.18, 0.0],
        [0.226, 0.0],
        [0.25, 0.0008],
        [0.28, 0.0041],
        [0.31, 0.0112],
        [0.345, 0.0217],
        [0.39, 0.0389],
        [0.425, 0.055],
        [0.487, 0.085],
        [0.531, 0.103],
        [0.565, 0.113],
        [0.604, 0.1205],
        [0.629, 0.1236],
        [0.641, 0.1241],
        [0.649, 0.1218],
        [0.655, 0.118],
        [0.656, 0.114],
    ]
)


def height(r):
    # Nonuniform cubic Hermite interpolant. Both the slip and the platter
    # follow the same profile to keep the glaze clear of the base.
    x, y = PROF.T
    slope = np.gradient(y, x)
    j = np.clip(np.searchsorted(x, r) - 1, 0, len(x) - 2)
    dx = x[j + 1] - x[j]
    t = np.clip((r - x[j]) / dx, 0.0, 1.0)
    return (
        y[j]
        + (y[j + 1] - y[j]) * t * t * (3.0 - 2.0 * t)
        + dx * t * (1.0 - t) * ((1.0 - t) * slope[j] - t * slope[j + 1])
    )


def ceramic():
    base = [
        (0.0, -0.023),
        (0.157, -0.023),
        (0.169, -0.025),
        (0.172, -0.036),
        (0.175, -0.038),
        (0.203, -0.038),
        (0.207, -0.034),
        (0.211, -0.023),
        (0.231, -0.022),
        (0.27, -0.018),
        (0.315, -0.01),
        (0.38, 0.015),
        (0.49, 0.063),
        (0.55, 0.09),
        (0.61, 0.103),
        (0.64, 0.105),
        (0.653, 0.108),
    ]
    rings = np.linspace(0.656, 0.0, 249)
    lathe("Black celadon platter", C, base + list(zip(rings, height(rings))), bronze(), 480)
    # Hand-painted slip under the clear glaze.
    s = Shader("Slip", rough=0.42, coat=0.026, cr=0.225, spec=0.084)
    x = s.tex()
    r = s.vec("LENGTH", x)
    n = s.noise(x, 16.0, 4.0)
    veins = s.noise(x, 355.0, 2.1)
    color = s.ramp(n, [(0.0, "#855333"), (0.42, "#826242"), (0.66, "#946e4b"), (0.9, "#a48561")])
    s.surface(color)
    s.bump(veins, 0.00047, 0.23)
    theta = np.linspace(1.195, 4.63, 352)
    u = (theta - theta[0]) / (theta[-1] - theta[0])
    width = np.minimum(1.0, np.maximum(1.0e-7, np.sin(np.pi * u**1.35) * 1.063)) ** 0.578 * 0.066
    middle = 0.234 + 0.096 * u + 0.003 * np.sin(theta * 6.1)
    r = middle[:, None] + (
        width * (1.0 + 0.010 * np.sin(theta * 53) + 0.004 * np.sin(theta * 137))
    )[:, None] * np.linspace(-1, 1, 51)
    a = theta[:, None]
    points = (
        C
        + r[:, :, None] * (np.cos(a)[:, :, None] * R + np.sin(a)[:, :, None] * F)
        + (height(r) + 0.00036)[:, :, None] * UP
    )
    mesh("Wheat brushstroke", points.reshape(-1, 3), strip(len(theta), 51, False), s.mat)
    # Shallow pool and rolled meniscus beneath the braise.
    syrup = Shader("Reduced sauce", "#240b04", 0.15, coat=0.51, cr=0.069, trans=0.25, ior=1.413)
    q = syrup.tex()
    syrup.bump(syrup.noise(q, 125.0), 0.00026, 0.12)
    lathe(
        "Sauce",
        C,
        [
            (0.0, 0.00022),
            (0.153, 0.00022),
            (0.166, 0.00042),
            (0.19, 0.0008),
            (0.189, 0.0012),
            (0.182, 0.00144),
            (0.181, 0.00143),
            (0.17, 0.00144),
            (0.0, 0.00144),
        ],
        syrup.mat,
        288,
    )


def cloth():
    s = Shader("Indigo linen", rough=0.59, sheen=0.088, spec=0.095)
    q = s.tex()
    x, y, z = s.xyz(q)
    n = s.noise(q, 217.0, 2.7)
    f = s.noise(q, 13.0, 4.1)
    warp = s.val("SINE", s.mad(x, 812.0, s.mul(n, 1.31)))
    weft = s.val("SINE", s.mad(z, 627.0, s.mul(n, 1.18)))
    weave = s.mul(weft, warp)
    h = s.mad(weave, 0.207, s.mad(n, 0.48, s.mul(f, 0.52)))
    color = s.ramp(h, [(0.20, "#141519"), (0.41, "#252429"), (0.57, "#2e2d34"), (0.78, "#5e5652")])
    s.surface(color)
    s.bump(h, 0.00168, 0.8)
    box("Tablecloth", (0.0, -0.24, 0.0), (10.0, 0.142, 8.0), s.mat, az=-13.0)


def rosemary():
    rng = np.random.default_rng(912)
    stalk = simple("Stem", "#627022", 0.486, coat=0.114)
    s = Shader("Rosemary", rough=0.41, coat=0.175, cr=0.189, sss=0.054, size=0.002)
    uv = s.attr("Pigment")
    u, v, w = s.xyz(uv)
    h = s.noise(s.pos(), 540.0, detail=3.0)
    col = s.ramp(
        s.mad(w, 0.65, s.mad(h, 0.28, s.mul(u, 0.14))),
        [
            (0.13, "#1c280c"),
            (0.37, "#344511"),
            (0.55, "#5c7117"),
            (0.71, "#8b9c2f"),
            (0.92, "#9ea843"),
        ],
    )
    mid = s.map(s.val("ABSOLUTE", v), 0.24, 0.0)
    s.surface(s.mix(s.mul(mid, 0.36), col, "#c3cc69"))
    s.bump(h, 0.00023, 0.32)

    def curve(t):
        p = (0.220 + 0.05 * np.sin(t * pi * 1.024)) * R + (-0.228 + 0.402 * t) * F
        return C + p + (0.006 + 0.03 * sin(pi * t) + height(np.linalg.norm(p))) * UP

    path(
        "Sprig",
        [curve(t) for t in np.linspace(0.0, 1.0, 10)],
        0.0029,
        stalk,
        radii=np.linspace(1.0, 0.48, 10),
    )
    for j, t in enumerate([0.207, 0.311, 0.412, 0.532, 0.648, 0.759, 0.846, 0.932]):
        for i in range(3 if j % 2 == 0 else 2):
            sign = 1.0 if i == 0 else -1.0
            dx = sign * rng.uniform(0.082, 0.139) if i < 2 else rng.uniform(-0.023, 0.024)
            dz = rng.uniform(0.031, 0.092) if i < 2 else rng.uniform(0.076, 0.101)
            dx *= 1.0 - 0.415 * t
            dz *= 1.0 - 0.57 * t
            w = unit(dz * R - dx * F)
            mid = curve(t)
            v = []
            color = []
            variation = rng.uniform(0.142, 0.742)
            drift = rng.uniform(-0.012, 0.013)
            a = rng.uniform(0.00487, 0.00712)
            b = rng.uniform(-0.019, 0.008)
            c = rng.uniform(-0.6, 0.6)
            d = rng.uniform(-0.039, 0.027) if i < 2 else rng.uniform(0.021, 0.057)
            for u in np.linspace(0.0, 1.0, 20):
                p = mid + u * dx * R + dz * (1.23 * u - 0.23 * u**2) * F + drift * sin(pi * u) * w
                p += UP * (u * d + sin(pi * u) * b)
                lower = height(np.linalg.norm((p - C)[[0, 2]])) + C[1] + 0.004
                p[1] = max(lower, p[1])
                width = a * (sin(np.pi * u) ** 0.71 + 0.015)
                for q in np.linspace(-1.0, 1.0, 7):
                    v.append(p + width * q * w + UP * width * (0.41 * q * q + c * q))
                    color.append([u, q, variation])
            o = mesh("Needle", v, strip(20, 7, False, flip=True), s.mat)
            attribute(o, "Pigment", color)
            mod = o.modifiers.new("Leaf thickness", "SOLIDIFY")
            mod.thickness = 0.00076


def sticks():
    steel = simple("Polished inox", "#e5e2dd", 0.117, 0.93)
    a = A([0.07, -0.069, -0.145])
    b = A([0.131, 0.01, 0.119])
    rod("Lower front", a, a - 0.904 * R - 0.015 * F + 0.611 * UP, 0.0089, steel, 0.0145, 0.0013)
    rod("Lower back", b, b - 0.861 * R - 0.164 * F + 0.874 * UP, 0.0089, steel, 0.0145, 0.0013)
    upper = create("Peeling grip")
    for k in [-1, 1]:
        p = A([-0.013, -0.036, -0.0215]) if k < 0 else A([-0.007, -0.029, 0.037])
        direction = 1.18 * R - 0.135 * F + UP * (0.847 - 0.028 * k)
        o = rod("Upper", p, p + direction, 0.00865, steel, 0.0165, 0.0013)
        o.parent = upper
    return upper


def prepare(shot, options):
    world("studio", 0.315, 20.0)
    light("Key", -0.38 * R - 0.77 * F + 0.68 * UP, C, 8.7, (0.244, 0.135), "#f6f2ff")
    light("Warm fill", 1.07 * R + 0.26 * F + 0.59 * UP, C, 12.4, (0.51, 0.59), "#ffe2c4")
    light("Under silk", -0.692 * R + 0.58 * F + 0.348 * UP, C, 4.85, (0.46, 0.59), "#fdd6b7")
    light("Tall strip", -0.95 * R + 0.42 * F + 0.49 * UP, C, 1.96, (0.078, 0.69), "#eeefff")
    light("Back strip", 0.425 * R - 0.96 * F + 0.43 * UP, C, 2.91, (0.24, 0.61), "#e7ebff")
    light("Soft strip", 0.17 * R + 0.78 * F + 0.675 * UP, C, 6.2, (0.61, 0.84), "#f6f6ff")
    cloth()
    ceramic()
    rosemary()
    return dict(mats=[glaze(), glaze(True)], grip=sticks())


def animate(shot, a, state, frame, src):
    u = smooth((frame - 169) / 166.0)
    v = smooth((frame - 195) / 150.0)
    w = smooth((frame - 144) / 88.0)
    center = [0.016 + 0.045 * u, 0.074 + 0.167 * u, 0.005 + 0.071 * u]
    look(
        center,
        -166.75 - 4.25 * u,
        39.5 - 6.25 * u,
        1.349 - 0.042 * w + 0.491 * v,
        64.0,
        3.27,
        [0.00 + 0.06 * u, 0.14 + 0.083 * u, -0.03 + 0.075 * u],
    )
    food(src, state["mats"], "Dongpo pork belly")
    state["grip"].location = control(shot, frame / shot.fps)[0]
