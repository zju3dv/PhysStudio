"""Run the two-affine-body Dynamic Duo launch and save the native boat schema."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import warp as wp

from . import bearing, boat, scenes
from .mpm import MPM
from .simulate import save


def snapshot(out):
    root = Path(__file__).parent
    dst = out / "source"
    dst.mkdir()
    paths = [
        root / file
        for file in [
            "simulate.py",
            "simulate_bearing.py",
            "scenes.py",
            "boat.py",
            "bearing.py",
            "checkpoint.py",
            "mpm.py",
            "fem.py",
            "fem_ipc.cpp",
        ]
    ]
    paths += sorted(root.glob("fem_multi*"))
    hashes = {}
    for path in paths:
        if path.is_file():
            copied = dst / path.name
            shutil.copyfile(path, copied)
            hashes[path.name] = hashlib.sha256(copied.read_bytes()).hexdigest()
    return hashes


def reload_state(c, out, schedule, m, fem):
    """Resume a stopped recording from the last fully logged APIC sample."""
    from .checkpoint import restore

    if (out / "complete.json").exists():
        raise FileExistsError("Already complete")
    from .checkpoint import recover

    frames, step = recover(c, out, schedule)
    index = len(frames) - 1
    with np.load(out / "frames" / f"{index:05d}.npz") as data:
        if int(data["step"]) != step or "C" not in data or "log_j" not in data:
            raise ValueError("A complete APIC state is required")
        restore(m, data)
        fem.x, fem.v = data["fem"], data["fem_v"]
        fem.A, fem.com = data["A"], data["com"]
        fem.rotor_A, fem.rotor_com = data["rotor_A"], data["rotor_com"]
        hat = data["xhat"]
        omega, theta, torque = map(float, (data["omega"], data["theta"], data["torque"]))
    impulse = np.asarray(frames[-1].get("accumulated_impulse", [0.0, 0.0, 0.0]))
    print("Restored APIC and both affine bodies at step", step, flush=True)
    return frames, hat, omega, theta, torque, impulse, step


def simulate(c, out, device, resume=False):
    start = time.perf_counter()
    if not resume:
        out.mkdir(exist_ok=False, parents=True)
        (out / "frames").mkdir()
    geo = bearing.geometry(c)
    rest, ids = geo["rest"], geo["prop_ids"]
    h, N = c["h"], c["substeps"]
    fem = bearing.build_solver(c, geo)
    if not resume:
        x = bearing.water(c, geo)
        c.update(
            initial=len(x),
            capacity=len(x),
            vertices=len(rest),
            triangles=len(geo["faces"]),
            source_sha256=snapshot(out),
            dt_mpm=h / N,
            warp_version=wp.__version__,
            device=str(wp.get_device(device)),
        )
        (out / "config.json").write_text(json.dumps(c, indent=2) + "\n")
        save(out / "static.npz", **geo, vertex_mass=fem.mass)
    n = c["initial"]
    kw = {
        k: c[k]
        for k in ["density", "dx", "ppc", "lower", "upper", "bulk", "viscosity", "wall_friction"]
    }
    m = MPM("water", n, device=device, **kw)
    schedule = scenes.schedule(c)
    if len(np.unique(schedule)) != len(schedule) or len(schedule) < 2:
        raise ValueError("Require 2 <= frames <= steps + 1")
    capture = {step: i for i, step in enumerate(schedule)}
    stats = {}
    if resume:
        hist, hat, omega, theta, torque, impulse, first = reload_state(c, out, schedule, m, fem)
        start -= hist[-1]["elapsed"]
    else:
        m.add(x)
        omega = theta = torque = 0.0
        impulse = np.zeros(3)
        hist = []
        hat = x.copy()
        first = 0
    print(
        "setup",
        n,
        "water particles,",
        len(rest),
        "FEM vertices,",
        c["steps"],
        "steps, N",
        N,
        flush=True,
    )

    def record(step):
        d = m.diagnostics()
        if not d["finite"] or d["escapes"] or d["inversions"] or d["max_speed"] > 35.0:
            raise FloatingPointError(d)
        pos, v = m.x.numpy(), m.v.numpy()
        ext = fem.external(pos, hat) if step else pos
        i = capture[step]
        save(
            out / "frames" / f"{i:05d}.npz",
            x=ext,
            x_internal=pos,
            xhat=hat,
            v=v,
            t=step * h,
            step=step,
            fem=fem.x,
            fem_v=fem.v,
            J=m.J.numpy(),
            color=np.zeros(n, "B"),
            C=m.C.numpy(),
            log_j=m._s.log_j.numpy(),
            contact=fem.contact,
            pinned=geo["pins"],
            theta=theta,
            omega=omega,
            torque=torque,
            A=fem.A,
            com=fem.com,
            rotor_A=fem.rotor_A,
            rotor_com=fem.rotor_com,
        )
        walls = np.minimum(fem.x.min(axis=0) - c["lower"], c["upper"] - fem.x.max(axis=0))
        row = dict(
            step=step,
            frame=i,
            t=step * h,
            external_count=fem.external_count,
            max_correction=float(np.linalg.norm(pos - ext, axis=1).max()),
            displacement=float(np.linalg.norm(fem.x - rest, axis=1).max()),
            wall_gap=walls.tolist(),
            com=fem.com.tolist(),
            rotor_com=fem.rotor_com.tolist(),
            **d,
            **stats,
            elapsed=time.perf_counter() - start,
        )
        hist.append(row)
        with (out / "frames.jsonl").open("a") as fp:
            print(json.dumps(row, allow_nan=False), file=fp)
        roll = np.degrees(np.arctan2(fem.A[2, 1], fem.A[2, 2]))
        yaw = np.degrees(np.arctan2(fem.A[1, 0], fem.A[0, 0]))
        print(
            f"{i:03d} t={step*h:.3f} vmax={d['max_speed']:.2f} com={fem.com.round(4)} "
            f"roll={roll:.1f} yaw={yaw:.1f} w={omega:.1f} "
            f"bearing_um={stats.get('radial_gap',0.)*1e6:.1f}/{stats.get('axial_gap',0.)*1e6:.1f} "
            f"nwt={stats.get('newton',0)} wall={row['elapsed']:.1f}",
            flush=True,
        )

    if not resume:
        record(0)
    with (out / "steps.jsonl").open("a" if resume else "x", buffering=1) as fp:
        for k in range(first + 1, c["steps"] + 1):
            # Speed is measured after a full coupled solve. Only the tangential
            # motor force couple is supplied to the next solve.
            motor = bearing.drive(c, k * h, omega)
            loads = bearing.motor_load(geo, fem.x, motor)
            before = time.perf_counter()
            fn, ft, vb, hat, stats = fem.step(
                m.x.numpy(), m.v.numpy(), m.mass, h, N, xhat=hat, loads=loads
            )
            stats["fem_seconds"] = time.perf_counter() - before
            omega = bearing.spin(fem, geo)
            theta = bearing.angle(fem, theta)
            axis = fem.A[:, 0] / np.linalg.norm(fem.A[:, 0])
            center = fem.rotor_com + fem.rotor_A @ (geo["axis"] - fem.rotor_rest_center)
            torque = float(np.cross(fem.x[ids] - center, fem.contact[ids]).sum(0) @ axis)
            # The bearing exchanges internal forces, so momentum of both
            # bodies changes by gravity, water contact and the motor's
            # (zero) net force. A floor impact would invalidate this audit.
            gap = np.minimum(fem.x.min(0) - c["lower"], c["upper"] - fem.x.max(0))
            impulse += h * (fem.mass.sum() * fem.gravity + (fem.contact + loads).sum(0))
            momentum = fem.mass @ fem.v
            clearances = bearing.blade_clearances(c, geo, fem.x, fem.A)
            if min(clearances.values()) <= 0:
                raise FloatingPointError(f"Blade separation lost at step {k}: {clearances}")
            stats.update(
                omega=omega,
                theta=theta,
                motor_torque=float(motor),
                hydro_torque=torque,
                contact_N=fem.contact.sum(0).tolist(),
                thrust_N=float(fem.contact[ids].sum(0) @ axis),
                bearing_thrust_N=float(stats["hull_bearing_force"] @ axis),
                accumulated_impulse=impulse.tolist(),
                solid_momentum=momentum.tolist(),
                impulse_error=(momentum - impulse).tolist(),
                gap_to_tank=gap.tolist(),
                affine_error=float(np.linalg.norm(fem.A.T @ fem.A - np.eye(3))),
                load_imbalance=float(np.linalg.norm(loads.sum(0))),
                **clearances,
            )
            print(json.dumps(dict(step=k, **stats), allow_nan=False), file=fp)
            if min(stats["axial_gap"], stats["radial_gap"]) <= 0:
                raise FloatingPointError(f"Bearing clearance lost at step {k}")
            m.set_contact(fn, ft, vb)
            m.advance(h, N)
            if k in capture:
                record(k)
    result = dict(
        case="boat",
        frames=len(hist),
        elapsed=time.perf_counter() - start,
        max_speed=max(r["max_speed"] for r in hist),
        peak_contacts=max(r.get("contacts", 0) for r in hist),
        last=hist[-1],
    )
    (out / "complete.json").write_text(json.dumps(result, indent=2) + "\n")
    print("complete", out, flush=True)


def audit(out, count=None):
    report = boat.audit(out, count)
    s = report["summary"]
    rows = list(map(json.loads, (out / "steps.jsonl").read_text().splitlines()[: s["steps"]]))
    s.update(
        min_axial_gap=min(r["axial_gap"] for r in rows),
        min_radial_gap=min(r["radial_gap"] for r in rows),
        peak_rotor_affine_error=max(r["rotor_affine_error"] for r in rows),
        peak_motor_imbalance=max(r["load_imbalance"] for r in rows),
        max_bearing_imbalance=max(r["bearing_balance"] for r in rows),
        bearing_active_steps=sum(r["bearing_pairs"] > 0 for r in rows),
        avg_thrust_N=float(np.mean([r["thrust_N"] for r in rows])),
    )
    cfg = json.loads((out / "config.json").read_text())
    budget = cfg["max_iter"]
    if "hull_clearance" in rows[-1]:
        for name in ("hull_clearance", "blade_stop_clearance", "blade_shaft_clearance"):
            s["min_" + name] = min(r[name] for r in rows)
    s.update(
        fem_misses=sum(r["fem_residual"] >= cfg["tol"] for r in rows),
        particle_misses=sum(r["particle_residual"] >= cfg["tol"] for r in rows),
        max_step_impulse_error=max(r["momentum_error"] for r in rows),
        impulse_misses=sum(r["momentum_error"] > cfg["impulse_tol"] for r in rows)
        if cfg.get("impulse_tol")
        else None,
    )
    if "solid_momentum" in rows[-1]:
        errors = np.asarray([r["impulse_error"] for r in rows])
        s.update(
            mean_bearing_thrust_N=float(np.mean([r["bearing_thrust_N"] for r in rows])),
            peak_impulse_error=float(np.linalg.norm(errors, axis=1).max()),
            final_momentum=rows[-1]["solid_momentum"],
            final_impulse_error=rows[-1]["impulse_error"],
            min_step_wall_gap=np.min([r["gap_to_tank"] for r in rows], axis=0).tolist(),
        )
    with np.load(out / "static.npz") as geo:
        hub = geo["axis"]
        sleeve = geo["sleeve_ids"]
        ref = geo["rest"][0]
    # Re-measure clearances from the two saved meshes, independently of
    # the implicit bearing's diagnostics. Rim coordinates are in the shaft
    # frame, so rigid motion of the whole craft drops out of both checks.
    for frame, row in enumerate(report["frames"]):
        with np.load(out / "frames" / f"{frame:05d}.npz") as data:
            xyz = data["fem"]
            rings = (xyz[sleeve] - xyz[0]) @ np.linalg.inv(data["A"]).T + ref - hub
            bore = rings[2:, :, 1:]
            edge = np.roll(bore, -1, axis=1) - bore
            areas = bore[..., 0] * edge[..., 1] - bore[..., 1] * edge[..., 0]
            distances = areas / np.linalg.norm(edge, axis=-1)
            row["mesh_radial_gap"] = float(distances.min() - cfg["shaft_r"])
            row["mesh_axial_gap"] = float(
                cfg["half_length"] + cfg["axial_gap"] - np.abs(rings[..., 0]).max()
            )
            row["reaction_thrust_N"] = (
                float(-np.dot(rows[row["step"] - 1]["bearing_force"], data["A"][:, 0]))
                if row["step"]
                else 0.0
            )
    s["mesh_radial_gap"] = min(r["mesh_radial_gap"] for r in report["frames"])
    s["mesh_axial_gap"] = min(r["mesh_axial_gap"] for r in report["frames"])
    s["mean_sampled_bearing_thrust_N"] = float(
        np.mean([r["reaction_thrust_N"] for r in report["frames"]])
    )
    s["capped_particle_iterations"] = sum(r["particle_iters"] >= budget for r in rows)
    path = "bearing_audit.json" if count is None else f"bearing_audit_first{count}.json"
    with (out / path).open("x") as fp:
        print(json.dumps(report, indent=2), file=fp)
    print(json.dumps(s, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a stopped full-state run with its saved settings",
    )
    parser.add_argument("--count", type=int, help="Audit the first N recorded frames")
    args = parser.parse_args()
    if args.resume:
        if args.audit_only or args.set:
            parser.error("--resume requires the original settings")
        wp.init()
        simulate(
            json.loads((args.out / "config.json").read_text()), args.out, args.device, resume=True
        )
    elif not args.audit_only:
        c = bearing.settings()
        for option in args.set:
            key, value = option.split("=", 1)
            c[key] = type(c[key])(value)
        wp.init()
        simulate(scenes.finalize(c), args.out, args.device)
    audit(args.out, args.count)


if __name__ == "__main__":
    main()
