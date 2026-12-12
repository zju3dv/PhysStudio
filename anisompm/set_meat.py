"""Skirt steak, olive board, a steel press and a frosted-glass butcher's stamp."""
from .atelier import (
    A,
    Shader,
    assign,
    box,
    bpy,
    create,
    food,
    lathe,
    light,
    look,
    np,
    path,
    pi,
    rod,
    simple,
    smooth,
    world,
)
from .presets import control


def beef(cut=False):
    s = Shader(
        "Cut muscle" if cut else "Skirt steak",
        rough=0.42,
        coat=0.068,
        cr=0.27,
        sss=0.035 if cut else 0.055,
        size=0.003,
        rad=(1.0, 0.42, 0.24),
        spec=0.255,
    )
    x = s.attr()
    d = s.attr("Damage", "Fac")
    q = s.join(
        s.dot(x, (0.9165, 0.0, -0.4)), s.dot(x, (0.0, 1.0, 0.0)), s.dot(x, (0.4, 0.0, 0.9165))
    )
    # Slow ripples in the director field and a finer disturbance keep
    # tendons, fat deposits and the surface striation in the same frame.
    q = s.warp(q, 5.1, (0.015, 0.045, 0.022), 3.0, 0.46)
    q = s.warp(q, 29.0, 0.0045, 3.0, 0.46)
    q = s.warp(q, 92.0, 0.0036, 2.0, 0.56)
    grain = s.noise(s.scale(q, (4.5, 63.0, 38.0)), detail=4.3, rough=0.57)
    muscle = s.noise(s.scale(q, (8.0, 145.0, 94.0)), detail=3.2, rough=0.57)
    fiber = s.noise(s.scale(q, (39.0, 389.0, 331.0)), detail=2.8, rough=0.59)
    micro = s.noise(q, 375.0, 3.0)
    mask = s.noise(s.scale(q, (5.4, 42.0, 26.0)), detail=4.0, rough=0.58)
    main = s.add(s.mul(grain, 0.33), s.mad(muscle, 0.24, s.mad(fiber, 0.26, s.mul(micro, 0.17))))
    marbling = s.mad(mask, 0.69, s.mad(grain, 0.21, s.mul(fiber, 0.10)))
    streak = s.map(marbling, 0.557, 0.666)
    if not cut:
        tint = s.ramp(
            main,
            [
                (0.27, "#2c0b11"),
                (0.398, "#581d22"),
                (0.49, "#6f2630"),
                (0.552, "#902e3a"),
                (0.622, "#c35f5d"),
                (0.75, "#d89984"),
            ],
        )
        fat = s.ramp(
            fiber, [(0.22, "#bb6362"), (0.46, "#e8a194"), (0.67, "#ffddc1"), (0.79, "#fff2de")]
        )
        col = s.mix(s.mul(streak, streak), tint, fat)
        grainline = s.vor(s.scale(q, (8.6, 128.0, 77.0)), feature="DISTANCE_TO_EDGE")
        fine = s.val("POWER", s.map(grainline, 0.064, 0.001), 2.0)
        vein = s.mul(fine, s.map(mask, 0.43, 0.64))
        col = s.mix(s.mul(vein, 0.215), col, fat)
        # Depth on the flank and interstitial connective tissue.
        height0 = s.dot(x, (0.0, 1.0, 0.0))
        value = s.mad(s.map(height0, 0.032, 0.068), 0.5, 0.43)
        fascia = s.noise(s.scale(q, (6.8, 127.0, 39.0)), detail=5.0, rough=0.63)
        col = s.mix(
            s.mul(s.map(height0, 0.053, 0.026), 0.65),
            col,
            s.ramp(
                fascia,
                [(0.30, "#631628"), (0.44, "#7d2931"), (0.545, "#be5d5d"), (0.713, "#d5998d")],
            ),
        )
        col = s.mix(1.0, col, value, "MULTIPLY")
        col = s.mix(s.mul(d, 0.26), col, "#ba3631")
        height = s.add(s.mul(muscle, 0.47), s.mad(fiber, 0.33, s.mul(grain, 0.20)))
        bump = s.bump(s.mad(fine, 0.074, height), 0.009, 0.68, coat=True)
        s.bump(micro, 0.00173, 0.66, bump)
        s.surface(col, s.mad(fiber, 0.25, 0.31))
    else:
        base = s.mad(
            s.noise(s.scale(q, (42.0, 192.0, 157.0)), detail=4.0), 0.68, s.mul(micro, 0.32)
        )
        col = s.ramp(
            base, [(0.26, "#5f1917"), (0.45, "#7f2426"), (0.56, "#992e2e"), (0.76, "#c5564c")]
        )
        s.surface(col, s.mad(micro, 0.23, 0.4), emit="#9f3833", glow=0.09, sss=0.16, size=0.006)
        s.bump(base, 0.0015, 0.51, coat=True)
    return s.mat


def olivewood():
    s = Shader("Olive board", rough=0.51, coat=0.062, cr=0.38, spec=0.18)
    x = s.tex()
    w = s.warp(s.scale(x, (0.67, 1.0, 1.0)), 2.6, 0.226, 3.0, 0.49)
    w = s.warp(w, 14.0, 0.024, 3.0, 0.45)
    u, v, z = s.xyz(w)
    # Quarter-sawn growth rings and narrow, locally split vessels.
    growth = s.val("SQRT", s.add(s.mul(z, z), s.val("POWER", s.add(v, 0.022), 2.0)))
    phase = s.mad(growth, 190.0, s.mul(s.noise(s.scale(w, (2.0, 32.0, 13.0)), detail=4.0), 1.3))
    annual = s.mad(s.val("SINE", phase), 0.5, 0.5)
    vessels = s.noise(s.scale(w, (10.0, 113.0, 81.0)), detail=4.0, rough=0.63)
    pores = s.noise(s.scale(x, (56.0, 402.0, 342.0)), detail=2.0)
    color = s.noise(s.scale(w, (4.2, 26.0, 13.5)), detail=4.0, rough=0.56)
    value = s.add(s.mul(vessels, 0.39), s.mad(annual, 0.040, s.mul(color, 0.57)))
    tone = s.ramp(
        value,
        [
            (0.26, "#1b0d07"),
            (0.36, "#352113"),
            (0.41, "#724830"),
            (0.492, "#b57346"),
            (0.55, "#c88e5b"),
            (0.637, "#e6ac73"),
            (0.79, "#f6cb9c"),
        ],
    )
    streak = s.mad(pores, 1.57, 0.143)
    # Dense latewood in a few rings. Cross grain on the end of the board.
    narrow = s.val("POWER", s.map(annual, 0.83, 1.0), 2.5)
    pore = s.mul(narrow, s.map(color, 0.49, 0.39))
    tone = s.mix(s.mul(pore, 0.53), tone, "#362012")
    shade = s.mad(s.map(z, -0.49, 0.28), 0.46, 0.732)
    tone = s.mix(1.0, tone, shade, "MULTIPLY")
    s.surface(s.mix(0.96, tone, streak, mode="MULTIPLY"), s.mad(vessels, 0.27, 0.27))
    bump = s.bump(vessels, 0.0048, 0.49)
    s.bump(pores, 0.0016, 0.37, bump, coat=True)
    return s.mat


def background():
    counter = Shader("Honed graphite", rough=0.53, coat=0.018, spec=0.16)
    uv = counter.tex()
    v = counter.noise(uv, 124, detail=3.0)
    counter.surface(counter.mix(v, "#090808", "#303033"))
    counter.bump(v, 0.001, 0.42)
    box("Worktop", (0.72, -0.142, 0.0), (8.0, 0.14, 7.0), counter.mat, 0.025)
    wood = olivewood()
    box("Olive wood slab", (0.776, -0.033, -0.098), (1.66, 0.072, 0.994), wood, 0.026, 10, az=-8.5)
    glass = simple("Bottle glass", "#fff9f2", 0.09, ior=1.47, trans=1.0)
    for center, az, c, layer in [
        ((0.33, 0.0, -0.976), 32.0, "#230906", 0.278),
        ((0.675, 0.0, -0.95), -5.0, "#7b8e16", 0.344),
    ]:
        p = A(center)
        x, y, z = p
        box("Glass cruet", (x, 0.209, z), (0.258, 0.555, 0.23), glass, 0.014, 6, az)
        liquid = Shader(
            "Olive oil" if layer > 0.3 else "Aged vinegar", c, 0.245, trans=0.77, ior=1.415
        )
        q = liquid.tex()
        v = liquid.noise(q, 18.0, detail=2.0)
        liquid.surface(liquid.mix(v, c, "#0b0702"))
        if layer > 0.3:
            liquid.surface(emit="#3c4704", glow=0.37)
        box("Liquid", (x, layer * 0.5 - 0.04, z), (0.242, layer, 0.214), liquid.mat, 0.007, 5, az)
        if layer > 0.3:
            box(
                "Punt",
                (x, -0.047, z),
                (0.241, 0.024, 0.216),
                simple("Reflected olive", "#b4c70f", 0.22, trans=0.31, emit="#b2d202", glow=0.4),
                0.01,
                5,
                az,
            )
    white = simple(
        "Ivory porcelain", "#fff9ef", 0.24, emit="#fef8f3", glow=0.38, coat=0.39, cr=0.12
    )
    c = A([1.537, -0.067, -0.86])
    prof = [
        (0.0, 0.0),
        (0.053, 0.0),
        (0.062, 0.005),
        (0.062, 0.012),
        (0.049, 0.021),
        (0.031, 0.028),
        (0.031, 0.04),
        (0.042, 0.054),
        (0.071, 0.063),
        (0.096, 0.08),
        (0.114, 0.096),
        (0.132, 0.12),
        (0.143, 0.145),
        (0.15, 0.174),
        (0.158, 0.193),
        (0.161, 0.198),
        (0.16, 0.202),
        (0.156, 0.204),
        (0.151, 0.201),
        (0.145, 0.185),
        (0.127, 0.145),
        (0.10, 0.112),
        (0.074, 0.091),
        (0.048, 0.085),
        (0.0, 0.081),
    ]

    def spout(q, angle):
        fac = (
            np.exp(-(((angle - pi) / 0.33) ** 2))[None, :]
            * np.maximum(0, (q[:, :, 1] - 0.095) / 0.109) ** 2
        )
        q[:, :, 0] = q[:, :, 0] * (1.0 + 0.24 * np.minimum(q[:, :, 1] / 0.18, 1.0)) - 0.112 * fac
        q[:, :, 1] += 0.022 * fac
        q[:, :, 2] *= 0.79
        return q

    lathe("Sauce boat", c, prof, white, 128, spout)
    path(
        "Porcelain loop",
        [
            c + v
            for v in [
                (0.16, 0.169, 0.0),
                (0.242, 0.195, 0.0),
                (0.271, 0.142, 0.0),
                (0.246, 0.086, 0.0),
                (0.17, 0.053, 0.0),
                (0.136, 0.098, 0.0),
            ]
        ],
        0.0156,
        white,
        radii=[1.4, 1.0, 1.0, 0.94, 0.77, 0.84],
    )


def press():
    chrome = simple("Pressed steel", "#f4ede7", 0.28, 0.79)
    box("Sole", (0.37, 0.069, -0.014), (0.101, 0.034, 0.30), chrome, 0.0038, 6, az=3.0)
    rod("Press post", (0.37, 0.081, -0.02), (0.37, 0.148, -0.02), 0.0115, chrome, edge=0.0015)
    rod("Ferrule", (0.37, 0.14, -0.02), (0.37, 0.177, -0.02), 0.0178, chrome, edge=0.0015)
    mahogany = Shader("Rosewood", rough=0.36, coat=0.24, cr=0.21)
    x = mahogany.tex()
    n = mahogany.noise(mahogany.scale(x, (184.0, 184.0, 9.0)), detail=3.0)
    mahogany.surface(mahogany.ramp(n, [(0.23, "#301309"), (0.44, "#512413"), (0.72, "#632c12")]))
    mahogany.bump(n, 0.0007, 0.3)
    rod("Handle", (0.37, 0.176, -0.02), (0.37, 0.426, -0.02), 0.016, mahogany.mat, edge=0.0085)


def stamp():
    # Hand-drawn silhouette on a thick transparent acrylic stamp.
    acrylic = simple(
        "Acrylic",
        "#ffeadf",
        0.157,
        trans=0.875,
        ior=1.46,
        coat=0.23,
        cr=0.17,
        emit="#ffece1",
        glow=0.045,
    )
    rim = simple("Engraved edges", "#fffaf0", 0.132, trans=0.69, ior=1.46, coat=0.22, cr=0.17)
    stand = create("Moving grip")
    stand.rotation_euler[1] = -0.31
    foot = rod("Foot", (0, -0.002, 0), (0, 0.017, 0), 0.095, acrylic, edge=0.003, segments=104)
    foot.parent = stand
    outline = [
        (-125, 121),
        (-116, 129),
        (-111, 137),
        (-110, 141),
        (-117, 150),
        (-104, 147),
        (-103, 157),
        (-100, 160),
        (-95, 154),
        (-92, 148),
        (-84, 150),
        (-86, 144),
        (-82, 138),
        (-74, 134),
        (-61, 129),
        (-42, 124),
        (-15, 121),
        (20, 120),
        (53, 121),
        (73, 119),
        (84, 116),
        (90, 111),
        (94, 100),
        (94, 80),
        (96, 65),
        (100, 57),
        (105, 50),
        (109, 38),
        (106, 28),
        (101, 41),
        (98, 43),
        (95, 56),
        (90, 69),
        (89, 91),
        (86, 85),
        (85, 64),
        (82, 54),
        (86, 43),
        (84, 35),
        (85, 24),
        (88, 21),
        (87, 17),
        (75, 17),
        (74, 23),
        (76, 36),
        (72, 43),
        (68, 51),
        (65, 39),
        (63, 27),
        (65, 19),
        (64, 17),
        (53, 17),
        (53, 23),
        (55, 29),
        (55, 43),
        (52, 51),
        (47, 55),
        (40, 64),
        (30, 65),
        (13, 61),
        (-4, 60),
        (-23, 62),
        (-40, 66),
        (-42, 49),
        (-38, 37),
        (-39, 25),
        (-35, 20),
        (-36, 17),
        (-48, 17),
        (-47, 31),
        (-51, 45),
        (-57, 55),
        (-59, 47),
        (-63, 30),
        (-62, 21),
        (-60, 17),
        (-74, 17),
        (-73, 25),
        (-69, 41),
        (-69, 64),
        (-81, 72),
        (-89, 82),
        (-93, 94),
        (-95, 104),
        (-101, 112),
        (-111, 110),
        (-122, 111),
        (-127, 115),
    ]
    shape = bpy.data.curves.new("Bovine stamp silhouette", "CURVE")
    shape.dimensions = "2D"
    shape.fill_mode = "BOTH"
    shape.bevel_depth = 0.00145
    shape.bevel_resolution = 3
    shape.extrude = 0.004
    sp = shape.splines.new("POLY")
    sp.points.add(len(outline) - 1)
    for p, (x, h) in zip(sp.points, outline):
        p.co = (x * 0.00104, h * 0.00114, 0.0, 1.0)
    sp.use_cyclic_u = True
    o = assign(create("Butcher seal", shape), acrylic)
    o.parent = stand
    for word, h, size in [("ANISOMPM", 0.115, 0.028), ("2020", 0.087, 0.026)]:
        t = bpy.data.curves.new("Relief", "FONT")
        t.body = word
        t.size = size
        t.align_x = "CENTER"
        t.align_y = "CENTER"
        t.extrude = 0.0011
        t.bevel_depth = 0.00048
        t.bevel_resolution = 2
        o = assign(create(word, t, (-0.003, h, 0.0057)), rim)
        o.parent = stand
    return stand


def prepare(shot, options):
    world("studio", 0.24, 27.0)
    p = (0.694, 0.04, 0.0)
    light("Front bounce", (-0.20, 0.83, 0.89), p, 42.0, (0.82, 0.58), "#ffdfc4")
    light("Skylight", (0.485, 1.48, -0.34), p, 23.0, (1.9, 0.83), "#fffbf7")
    light("Raking strip", (1.70, 0.65, -0.57), (0.87, 0.1, 0.0), 10.0, (0.61, 0.22), "#ffead9")
    light("Soft fill", (1.26, 0.26, 1.2), p, 8.0, (0.65, 0.62), "#f3edff")
    background()
    press()
    return dict(mats=[beef(), beef(True)], grip=stamp())


def animate(shot, a, state, frame, src):
    t = frame / shot.fps
    u = smooth((frame - 20) / 112.0)
    h = smooth((frame - 62) / 77.0)
    look(
        (0.711 + 0.014 * u + 0.044 * h, 0.159 + 0.010 * u + 0.037 * h, -0.104 + 0.014 * u),
        -10.1 + 3.9 * u,
        28.4 + 1.15 * u,
        1.419 - 0.025 * u + 0.155 * h,
        57.0,
        2.08,
        (0.725 + 0.192 * u, 0.064 + 0.063 * u, 0.023),
    )
    food(src, state["mats"], "Skirt steak")
    state["grip"].location = control(shot, t)[1] + [0.0, 0.027, 0.0]
