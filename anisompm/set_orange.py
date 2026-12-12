"""A pair of gold dessert forks pulls a radial slice across a stoneware plate."""
from .atelier import (
    A,
    Shader,
    UP,
    attribute,
    basis,
    bevel,
    box,
    cos,
    create,
    food,
    lathe,
    light,
    look,
    mesh,
    np,
    simple,
    sin,
    smooth,
    unit,
    world,
)
from .presets import control
from .vesicles import expand
from . import membranes

R, F = basis(-35.0)
C = -0.129 * R + 0.105 * F - 0.016 * UP


def juice(crack=False):
    s = Shader(
        "Torn pulp" if crack else "Orange juice vesicles",
        rough=0.246,
        ior=1.414,
        trans=0.394,
        coat=0.23,
        cr=0.148,
        sss=0.073,
        size=0.006,
        rad=(1.0, 0.54, 0.22),
    )
    x = s.attr()
    v, t, r = s.xyz(s.attr("Pulp"))
    n = s.noise(x, 174, 3.2, 0.58)
    h = s.noise(x, 483.0, 2.2, 0.46)
    seed = s.noise(x, 25.0, 3.8, 0.51)
    fac = s.add(s.mad(t, 0.422, s.mul(n, 0.255)), s.mad(seed, 0.129, s.mul(v, 0.185)))
    col = s.ramp(
        fac,
        [
            (0.0, "#823703"),
            (0.26, "#b95900"),
            (0.38, "#e98400"),
            (0.519, "#fda306"),
            (0.65, "#ffb412"),
            (0.77, "#ffbd29"),
            (0.91, "#ffc844"),
        ],
    )
    if crack:
        col = s.ramp(n, [(0.19, "#ae4900"), (0.48, "#eb7707"), (0.75, "#ffb424")])
        s.surface(col, rough=s.mad(n, 0.23, 0.19), trans=0.39, emit="#ff9c03", glow=0.149)
        s.bump(h, 0.0016, 0.55, coat=True)
    else:
        rim = s.mul(s.map(r, 0.05, 0.94), 0.43)
        col = s.mix(rim, col, "#d78017")
        s.surface(col, rough=s.mad(n, 0.185, 0.142), emit="#ffb908", glow=0.124)
        bump = s.bump(s.mad(v, 0.70, s.mul(n, 0.30)), 0.0015, 0.31, coat=True)
        s.bump(h, 0.00074, 0.383, bump, coat=True)
    return s.mat


def zest():
    s = Shader(
        "Pith and flavedo",
        rough=0.476,
        coat=0.041,
        cr=0.24,
        sss=0.12,
        rad=(1.0, 0.67, 0.31),
        size=0.005,
    )
    X = s.attr()
    x, y, z = s.xyz(X)
    r = s.val("SQRT", s.mad(x, x, s.mul(z, z)))
    n = s.noise(X, 57.0, 4.0)
    b = s.noise(X, 166.0, 3.0)
    h = s.noise(X, 489.0, 3.0)
    pores = s.vor(X, 270.0)
    pores = s.map(pores, 0.31, 0.08)
    rough = s.mad(h, 0.21, 0.32)
    ring = s.map(s.mad(n, 0.006, r), 0.2505, 0.2455)
    pith = s.ramp(
        s.mad(b, 0.64, s.mul(n, 0.36)),
        [(0.21, "#f98b03"), (0.46, "#ffcc1a"), (0.68, "#ffd43c"), (0.94, "#ffdf47")],
    )
    skin = s.ramp(
        s.mad(n, 0.37, s.mul(b, 0.63)),
        [(0.15, "#c86302"), (0.41, "#f98404"), (0.634, "#ffa41a"), (0.8, "#ffce52")],
    )
    col = s.mix(ring, skin, pith)
    s.surface(col, rough)
    elev = s.sub(s.mad(b, 0.6, s.mul(h, 0.4)), s.mul(pores, 0.32))
    s.bump(elev, 0.00208, 0.79, coat=True)
    return s.mat


def plate():
    top = Shader("Basalt", rough=0.37, coat=0.065, cr=0.27)
    q = top.pos()
    n = top.noise(q, 132.0, 3.1, 0.6)
    bump = top.noise(q, 27.0, 3.0)
    top.surface(top.ramp(n, [(0.29, "#151412"), (0.71, "#262225")]))
    top.bump(top.mad(n, 0.54, top.mul(bump, 0.46)), 0.0023, 0.64)
    box("Counter", (0.0, -0.094, 0.0), (6.0, 0.094, 6.0), top.mat)
    s = Shader("Spotted stoneware", rough=0.53, coat=0.046, cr=0.51, spec=0.154)
    q = s.tex()
    x, y, z = s.xyz(q)
    n = s.noise(q, 58.0, 4.0, 0.63)
    pores = s.noise(q, 384.0, 3.0, 0.61)
    vein = s.noise(q, 11.0, 4.0, 0.57)
    granite = s.noise(q, 196.0, 4.0, 0.57)
    ash = s.warp(q, 42.0, 0.021)
    cloud = s.vor(ash, 64.0)
    fleck = s.vor(ash, 198.0)
    light = s.mul(
        s.map(s.add(cloud, s.mad(granite, 0.38, -0.192)), 0.252, 0.072), s.map(n, 0.329, 0.632)
    )
    fine = s.mul(s.map(fleck, 0.283, 0.059), s.map(granite, 0.443, 0.629))
    value = s.add(s.mad(n, 0.46, s.mul(pores, 0.43)), s.mul(vein, 0.11))
    base = s.ramp(
        value,
        [
            (0.21, "#060506"),
            (0.37, "#141116"),
            (0.53, "#222023"),
            (0.642, "#302829"),
            (0.84, "#595052"),
        ],
    )
    mineral = s.mix(light, base, "#878483")
    mineral = s.mix(fine, mineral, "#6b625e")
    lip = s.map(s.mad(n, 0.004, y), 0.040, 0.046)
    mineral = s.mix(lip, mineral, "#a67a5a")
    s.surface(mineral, rough=s.mad(vein, 0.31, 0.437))
    s.bump(pores, 0.00125, 0.43)
    profile = [
        (0.0, -0.015),
        (0.265, -0.015),
        (0.282, -0.017),
        (0.288, -0.029),
        (0.293, -0.031),
        (0.318, -0.031),
        (0.322, -0.027),
        (0.327, -0.015),
        (0.405, -0.014),
        (0.478, -0.011),
        (0.509, -0.007),
        (0.53, -0.001),
        (0.545, 0.009),
        (0.555, 0.019),
        (0.561, 0.033),
        (0.562, 0.038),
        (0.561, 0.041),
        (0.559, 0.043),
        (0.557, 0.0435),
        (0.555, 0.043),
        (0.552, 0.041),
        (0.548, 0.036),
        (0.543, 0.027),
        (0.536, 0.019),
        (0.528, 0.012),
        (0.515, 0.006),
        (0.49, 0.002),
        (0.462, 0.0),
        (0.44, 0.0),
        (0.0, 0.0),
    ]
    lathe("Dinner plate", C, profile, s.mat, 264)


def fork(name, left, mat):
    base = create(name)
    outward = unit((-R - 0.218 * F) if left else (R - 0.625 * F))
    width = unit(np.cross(outward, UP))
    wa = 0.033

    def spine(t):
        if left:
            if t < 0.212:
                return 1.97 * t - 6.03 * t * t + 9.15 * t**3
            return 0.233856 + 0.65 * (t - 0.212) + 0.02 * smooth((t - 0.223) / 0.20)
        if t < 0.21:
            return 1.65 * t - 7.10 * t * t + 12.1 * t**3
        return 0.14555 + 0.268 * (t - 0.21) + 0.012 * smooth((t - 0.24) / 0.20)

    def point(t, s, h):
        slope = (spine(t + 0.0001) - spine(t - 0.0001)) / 0.0002
        normal = unit(UP - outward * slope)
        cupping = 1.0 - smooth((t - 0.15) / 0.121)
        crossfall = cupping * 0.0048 * (s / wa) ** 2
        twist = (0.145 if left else -0.107) * (1.0 - smooth((t - 0.21) / 0.27))
        return (
            outward * t
            + UP * spine(t)
            + width * s * cos(twist)
            + normal * (crossfall + h + s * sin(twist))
        )

    # One open skin for the shoulders and all four tines. The solidify
    # modifier closes it, then bevel rolls both rims of the stamped sheet.
    vtx = []
    faces = []
    order = {}

    def vertex(t, w):
        key = (round(t, 7), round(w, 7))
        if key not in order:
            order[key] = len(vtx)
            vtx.append(point(t, w, 0.0))
        return order[key]

    def band(sections):
        prev = None
        for t, p in sections:
            cur = [vertex(t, w) for w in p]
            if prev is not None:
                for j in range(len(p) - 1):
                    faces.append([prev[j], prev[j + 1], cur[j + 1], cur[j]])
            prev = cur

    pitch = 0.017
    step = 0.119 if left else 0.134
    keys = []
    for index in range(4):
        center = pitch * (index - 1.5)
        sections = []
        for u in np.linspace(0.0, 1.0, 37):
            s = center * (0.93 + 0.07 * smooth(u))
            r = 0.00037 + (0.00472) * u**0.74 + 0.00029 * smooth((u - 0.88) / 0.12)
            sections.append((u * step, [s - r, s, s + r]))
        band(sections)
        keys.extend(sections[-1][1])
    sections = []
    for t in np.linspace(step, 0.63, 124):
        w = (
            0.03088
            + 0.0011 * smooth((t - step) / 0.04)
            - 0.0224 * smooth((t - 0.152) / 0.097)
            + 0.0042 * smooth((t - 0.238) / 0.169)
        )
        sections.append((t, A(keys) * w / 0.03088))
    band(sections)
    shape = mesh("Forged fork", vtx, np.array(faces), mat)
    shape.parent = base
    mod = shape.modifiers.new("Blade continuity", "SUBSURF")
    mod.subdivision_type = "CATMULL_CLARK"
    mod.levels = 2
    mod.render_levels = 2
    mod = shape.modifiers.new("Blade thickness", "SOLIDIFY")
    mod.thickness = 0.00635
    mod.offset = 0.0
    mod.use_even_offset = True
    bevel(shape, 0.00221, 5, True, False)
    return base


def prepare(shot, options):
    world("studio", 0.221, 11.0)
    light("Window", -0.59 * R + 0.21 * F + 1.08 * UP, C, 19.4, (0.61, 0.517), "#fff3e8")
    light("Pearl reflector", 0.67 * R - 0.39 * F + 0.91 * UP, C, 12.3, (0.424, 0.357), "#fff6ee")
    light("Amber gleam", -0.10 * R - 0.81 * F + 0.39 * UP, C, 1.35, (0.29, 0.040), "#ffd65c")
    light("Counter reflection", 0.55 * R + 0.67 * F + 0.24 * UP, C, 5.2, (0.61, 0.32), "#ffebcd")
    light("Gold kicker", -0.84 * R + 0.18 * F + 0.31 * UP, C, 3.65, (0.264, 0.43), "#ffffee")
    light("White strip", 0.85 * R - 0.35 * F + 0.29 * UP, C, 2.92, (0.309, 0.486), "#fffaed")
    plate()
    flag = simple("Black card", "#38312e", 0.72, spec=0.04)
    for sign in (-1.0, 1.0):
        o = box(
            "Edge flag",
            0.62 * R * sign + 0.106 * UP + 0.72 * F,
            (0.43, 0.51, 0.612),
            flag,
            az=-35.0,
        )
        o.visible_camera = False
        o.visible_diffuse = False
        o.visible_shadow = False
        o.visible_transmission = False
    metal = simple("Champagne gold", "#e6b37c", 0.218, 0.96, coat=0.08, cr=0.16)
    return dict(
        wet=dict(np.load(options.root / "assets" / "membranes.npz")),
        syrup=simple(
            "Citrus strands",
            "#ffac05",
            0.195,
            ior=1.356,
            trans=0.49,
            coat=0.5,
            cr=0.12,
            emit="#ffb510",
            glow=0.28,
        ),
        mats=[juice(), juice(True), zest()],
        arms=[fork("West", True, metal), fork("East", False, metal)],
        pixels=np.load(options.root / "assets" / "vesicles_v2.npz")["pixels"],
    )


def animate(shot, a, state, frame, src):
    u = smooth(frame / 118.0)
    v = smooth((frame - 17) / 106.0)
    look(
        (-0.162 - 0.03 * v, -0.007 + 0.007 * u, 0.014 + 0.017 * v),
        -34.0 - 3.45 * u,
        42.35 + 2.5 * u,
        1.073 - 0.063 * u + 0.079 * v,
        57.0,
        4.1,
        (-0.115, 0.003, -0.016),
    )
    settings = expand(src, state["pixels"], passes=3)
    o = food(settings, state["mats"], "Valencia")
    attribute(o, "Pulp", settings["body"])
    wet = membranes.arrays(state["wet"], frame)
    if wet is not None:
        mesh("Cohesive strands", *wet, state["syrup"])
    t = frame / shot.fps
    centers = control(shot, t)
    shift = centers[1] - control(shot, 0.0)[1]
    state["arms"][0].location = shift + [-0.128, 0.0002, -0.082]
    state["arms"][1].location = [0.151, 0.0003, 0.045]
