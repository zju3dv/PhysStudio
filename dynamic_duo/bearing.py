"""Single marine screw with a bored sleeve, shaft and thrust collars.

The hull and shaft form one affine body. The rotor is a second affine body.
No center, orientation or angular speed is prescribed during integration.
"""
import numpy as np

from . import scenes


def settings():
    """All geometry, forces, torques and times are in SI."""
    return dict(case='boat', model='journal_bearing', h=.002, substeps=40,
                fps=24, steps=956, frames=240, dx=.010, ppc=4,
                lower=[-.36, -.195, 0.], upper=[1.14, .195, .435],
                water_level=.165, density=1000., bulk=125000.,
                viscosity=0., wall_friction=0., mu=.001,
                draft=.020, beam_scale=1.22, shaft_x=-.192, shaft_drop=.055,
                shaft_r=.005, half_length=.014, axial_gap=.0005,
                bore_r=.0055, collar_r=.010, collar_width=.003, hub_r=.012,
                blade_count=4, prop_r=.041, pitch=.0225, half_chord=.009,
                hull_mass=1.10, rotor_mass=.175, skeg_depth=0., ballast=0., bearing_mu=.008,
                stern_mass=.25, shaft_y=0., support_x=-.109,
                bearing_dhat=.00030, bearing_k=3.e5, hull_k=1.e4, rotor_k=1.e3,
                motor_torque=.74, motor_drag=.010, motor_start=.05, motor_end=.20,
                coast_start=1.32, coast_end=1.64,
                max_iter=800, tol=.005, impulse_tol=6.e-5, seed=202412)


def drive(c, t, omega):
    """The optional throttle ramp leaves viscous motor drag active during coast."""
    throttle = scenes.ramp(c['motor_start'], c['motor_end'], t)
    if c.get('coast_end', 0.) or c.get('coast_start', 0.):
        if not c['motor_end'] <= c['coast_start'] < c['coast_end']:
            raise ValueError('Invalid motor coast interval')
        throttle *= 1. - scenes.ramp(c['coast_start'], c['coast_end'], t)
    return c['motor_torque'] * throttle - c['motor_drag'] * omega


def geometry(c):
    """Build an open hull, an integral shaft and a separate annular propeller."""
    if not 0 < c['shaft_r'] < c['bore_r'] < c['collar_r'] < c['hub_r'] < c['prop_r']:
        raise ValueError('Inconsistent journal, collar or blade dimensions')
    if min(c['axial_gap'], c['bore_r'] - c['shaft_r']) <= c['bearing_dhat']:
        raise ValueError('Initial clearance must exceed the IPC activation distance')
    if c['blade_count'] < 2:
        raise ValueError('The balanced motor requires at least two blades')
    vertices, faces = scenes.hull_mesh(c)
    vertices[:, 1] *= c['beam_scale']
    hull = np.arange(len(vertices))
    axis = np.array([c['shaft_x'], c['shaft_y'], vertices[:, 2].min() - c['shaft_drop']])
    vertices = list(vertices)
    part = [0] * len(faces)
    facets = 12
    phi = 2. * np.pi * np.arange(facets) / facets

    def row(points):
        first = len(vertices)
        vertices.extend(points)
        return np.arange(first, len(vertices))

    def join(a, b, label, closed=True):
        for j in range(len(a) if closed else len(a) - 1):
            k = (j + 1) % len(a)
            faces.extend([[a[j], a[k], b[k]], [a[j], b[k], b[j]]])
            part.extend([label, label])

    def ring(dx, radius, dz=0.):
        offsets = np.column_stack([np.full(facets, dx), np.cos(phi) * radius,
                                   dz + np.sin(phi) * radius])
        return row(axis + offsets)

    def cap(ids, reverse):
        for j in range(1, len(ids) - 1):
            f = [ids[0], ids[j], ids[j + 1]]
            faces.append(f[::-1] if reverse else f)
            part.append(2)

    # A straight journal passes through the sleeve. The shaft support rises
    # toward the transom only after the forward retaining collar.
    a, b = c['shaft_r'], c['collar_r']
    length = c['half_length']
    inner = length + c['axial_gap']
    outer = inner + c['collar_width']
    stations = [(-outer, b, 0.), (-inner, b, 0.), (-inner, a, 0.),
                (inner, a, 0.), (inner, b, 0.), (outer, b, 0.),
                (outer, a, 0.), (outer + .006, a, 0.)]
    shaft = [ring(*s) for s in stations]
    if c.get('support_x'):
        # A 90 degree elbow keeps the flight of the shaft horizontal.
        # The support rises vertically to the bottom of the hull.
        bend = .017
        start = c['support_x'] - axis[0] - bend
        if start <= outer + .006:
            raise ValueError('Shaft elbow overlaps the bearing')
        shaft.append(ring(start, a))
        for angle, lift, radius in [(np.pi / 4, 0., a),
                                    (np.pi / 2, 0., .008),
                                    (np.pi / 2, c['shaft_drop'] + .014 - bend, .012)]:
            co, si = np.cos(angle), np.sin(angle)
            center = axis + [start + bend * si, 0., bend * (1. - co) + lift]
            offsets = np.column_stack([-si * radius * np.sin(phi), a * np.cos(phi),
                                       co * radius * np.sin(phi)])
            shaft.append(row(center + offsets))
    else:
        shaft.append(ring(-.144 - axis[0], a, c['shaft_drop'] + .014))
    for first, second in zip(shaft, shaft[1:]):
        join(first, second, 2)
    cap(shaft[0], True)
    cap(shaft[-1], False)
    # The bore radius is measured to the flat of each polygonal face.
    bore_vertex = c['bore_r'] / np.cos(np.pi / facets)
    sleeve = [ring(-length, c['hub_r']), ring(length, c['hub_r']),
              ring(length, bore_vertex), ring(-length, bore_vertex)]
    for first, second in zip(sleeve, sleeve[1:] + sleeve[:1]):
        join(first, second, 1)

    blades = []
    for i in range(c['blade_count']):
        rows = []
        for u, width in ((0., .52), (.28, .91), (.68, 1.), (.92, .65), (1., .2)):
            r = (1. - u) * (.92 * c['hub_r']) + u * c['prop_r']
            angle = 2 * np.pi * i / c['blade_count'] + .28 * u
            er = np.array([0., np.cos(angle), np.sin(angle)])
            et = np.array([0., -np.sin(angle), np.cos(angle)])
            chord = et + np.array([min(1.2, c['pitch'] / r), 0., 0.])
            section = axis + r * er + np.arange(-1., 2.)[:, None] * c['half_chord'] * width * chord
            rows.append(row(section))
            if len(rows) > 1:
                join(rows[-2], rows[-1], 1, closed=False)
        blades.append(np.concatenate(rows))
    # Optional solid ballast fin. Its center lies beneath the hull, close
    # to midships. The swept leading edge leaves the shaft unobstructed.
    fin = np.empty(0, dtype=np.int32)
    if c['skeg_depth'] > 0.:
        base = vertices[3 * 7 + 3][2]
        bottom = base - c['skeg_depth']
        section = [(-.12, base + .004), (-.108, bottom),
                   (.004, bottom), (.053, base + .004)]
        port, starboard = [row([(x, y, z) for x, z in section]) for y in [-.003, .003]]
        join(starboard, port, 2)
        cap(port, False)
        cap(starboard, True)
        fin = np.r_[port, starboard]
    rest = np.asarray(vertices)
    faces = np.asarray(faces, np.int32)
    part = np.asarray(part, np.uint8)
    rotor = np.unique(faces[part == 1])
    if np.intersect1d(rotor, faces[part != 1]).size:
        raise ValueError('Rotor and hull must not share degrees of freedom')
    return dict(rest=rest, faces=faces, part=part, axis=axis, axes=axis[None, :],
                pins=np.zeros(len(rest), bool), uv=np.zeros((len(rest), 2)),
                hull_ids=hull, fin_ids=fin, shaft_ids=np.array(shaft), sleeve_ids=np.array(sleeve),
                prop_ids=rotor, blade_ids=np.asarray(blades))


def water(c, geo):
    """Initialize only outside the hull, rotor and shaft IPC clearances."""
    from scipy.spatial import ConvexHull

    s = c['spacing']
    limits = [*c['upper'][:2], c['water_level']]
    samples = [np.arange(lo + .5 * s, hi, s) for lo, hi in zip(c['lower'], limits)]
    x = np.stack(np.meshgrid(*samples, indexing='ij'), axis=-1).reshape(-1, 3)
    mesh = geo['rest']
    margin = s * 1.26
    near = np.all((x > mesh.min(0) - margin) & (x < mesh.max(0) + margin), axis=1)
    points = x[near]
    inside = np.zeros(len(points), bool)
    # Use independent envelopes for blades. Water starts between the blades.
    shaft = geo['shaft_ids']
    for ids in (geo['hull_ids'], geo['sleeve_ids'].ravel(), *geo['blade_ids'],
                shaft[:8].ravel(), *(shaft[i:i+2].ravel() for i in range(7, len(shaft)-1))):
        selected = np.ones(len(points), bool)
        for plane in ConvexHull(mesh[ids]).equations:
            selected &= np.einsum('ij,j->i', points, plane[:3]) + plane[3] <= margin
        inside |= selected
    if len(geo['fin_ids']):
        selected = np.ones(len(points), bool)
        for plane in ConvexHull(mesh[geo['fin_ids']]).equations:
            selected &= np.einsum('ij,j->i', points, plane[:3]) + plane[3] <= margin
        inside |= selected
    keep = np.ones(len(x), bool)
    keep[near] = ~inside
    return x[keep]


def motor_load(geo, xyz, torque):
    """Apply a force couple around the current rotor axis with no net thrust.

    Apply the couple at a single circular cross-section. An affine transform
    maps this section to an ellipse whose plane normal is the spin axis.
    """
    ids = geo['sleeve_ids'][0]
    r = xyz[ids] - xyz[ids].mean(axis=0)
    axis = np.cross(r[0], r[len(ids) // 4])
    axis /= np.linalg.norm(axis)
    tangent = np.cross(axis, r)
    out = np.zeros_like(xyz)
    out[ids] = torque * tangent / np.square(tangent).sum()
    return out


def blade_clearances(c, geo, xyz, hull_A):
    """Conservative blade separation in the moving shaft's material frame.

    A plane separates the whole rotor from the hull bottom and one plane
    at each end of the sleeve separates the blades from the thrust stops
    and sloping support. A radial plane per blade bounds its distance from
    the shaft. These bounds apply throughout each triangle by convexity.
    """
    local = (xyz - xyz[0]) @ np.linalg.inv(hull_A).T + geo['rest'][0] - geo['axis']
    blades = local[geo['blade_ids']]
    directions = blades[:, :3, 1:].mean(axis=1)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    projected = np.einsum('ijk,ik->ij', blades[:, :, 1:], directions)
    bottom = local[geo['hull_ids'], 2].min()
    return dict(hull_clearance=float(bottom - local[geo['prop_ids'], 2].max()),
                blade_stop_clearance=float(c['half_length'] + c['axial_gap'] - np.abs(blades[..., 0]).max()),
                blade_shaft_clearance=float(projected.min() - c['shaft_r']))


def _angular_fit(points, velocity):
    """Mass-independent least-squares rotation estimate of an affine body."""
    r = points - points.mean(axis=0)
    v = velocity - velocity.mean(axis=0)
    second = r.T @ r
    inertia = np.trace(second) * np.eye(3) - second
    return np.linalg.solve(inertia, np.cross(r, v).sum(axis=0))


def spin(fem, geo):
    ids = geo['prop_ids']
    rotor = _angular_fit(fem.x[ids], fem.v[ids])
    ids = geo['hull_ids']
    hull = _angular_fit(fem.x[ids], fem.v[ids])
    axis = fem.A[:, 0] / np.linalg.norm(fem.A[:, 0])
    return float((rotor - hull) @ axis)


def angle(fem, previous):
    """Unwrap the measured rotor phase relative to the current shaft."""
    rel = np.linalg.solve(fem.A, fem.rotor_A)
    phi = np.arctan2(rel[2, 1] - rel[1, 2], rel[1, 1] + rel[2, 2])
    return float(previous + (phi - previous + np.pi) % (2 * np.pi) - np.pi)


def build_solver(c, geo):
    from .fem_multi import MultiFEM
    keys = ('shaft_r', 'bore_r', 'half_length', 'axial_gap', 'collar_r', 'hub_r',
            'bearing_mu', 'bearing_dhat', 'bearing_k', 'hull_mass', 'rotor_mass',
            'mu', 'max_iter', 'tol')
    fem = MultiFEM(geo['rest'], geo['faces'], rotor_ids=geo['prop_ids'],
                    axis=geo['axis'], radius=c['spacing'],
                    rigid_k=(c['hull_k'], c['rotor_k']), floor_z=0.,
                    impulse_tol=c.get('impulse_tol', 0.),
                    **{k: c[k] for k in keys})
    if c['ballast']:
        if not 0 < c['ballast'] < c['hull_mass'] or not len(geo['fin_ids']):
            raise ValueError('Ballast requires a fin and positive remaining hull mass')
        # Replace uniform shell mass by lighter hull and a dense ballast
        # fin, preserving the requested total mass and all gravity loads.
        ids = geo['fin_ids']
        fin_mass = fem.mass[ids].sum()
        density_ratio = (c['hull_mass'] - c['ballast']) / (c['hull_mass'] - fin_mass)
        fem.mass[fem.owner == 0] *= density_ratio
        fem.mass[ids] *= c['ballast'] / fem.mass[ids].sum()
    if c['stern_mass']:
        if not 0 < c['stern_mass'] < c['hull_mass'] or c['ballast']:
            raise ValueError('Choose one ballast distribution and leave positive shell mass')
        # Distribute a dense aft section across the inner floor of the hull.
        ids = geo['hull_ids'].reshape(-1, 7)[1:4, 2:5].ravel()
        fem.mass[fem.owner == 0] *= 1. - c['stern_mass'] / c['hull_mass']
        fem.mass[ids] += c['stern_mass'] / len(ids)
    if c['stern_mass'] or c['ballast']:
        fem.rest_center = np.average(fem.rest, axis=0, weights=fem.mass * (fem.owner == 0))
        fem.com = fem.rest_center.copy()
    return fem
