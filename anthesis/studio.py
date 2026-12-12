"""Background Blender 4.0 renderer for frozen Anthesis states."""
from pathlib import Path
import sys, os, time, hashlib, json, argparse
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anthesis.geometry import botanical


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def polymer(name, maps):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    shader = nodes.get("Principled BSDF")
    output = nodes.get("Material Output")

    def node(n):
        return nodes.new("ShaderNode" + n)

    def tint(color, mult, fac):
        a = node("MixRGB")
        a.blend_type = "MULTIPLY"
        link(fac, a.inputs[0])
        link(color, a.inputs[1])
        a.inputs[2].default_value = (*mult, 1.0)
        return a.outputs[0]

    def tex(path, height=False):
        x = node("TexImage")
        x.image = bpy.data.images.load(str(path), check_existing=True)
        x.extension = "EXTEND"
        if height:
            x.image.colorspace_settings.name = "Non-Color"
        return x.outputs[0]

    flower = name in ("lily", "rose", "dahlia")
    shader.inputs["Roughness"].default_value = 0.49 if flower else 0.52
    shader.inputs["Specular IOR Level"].default_value = 0.26
    if name in ("leaf", "bract") or flower:
        pigment = tex(maps / (name + ".png"))
        relief = tex(maps / (name + "_h.png"), True)
        attr = node("Attribute")
        attr.attribute_name = "development"
        sep = node("SeparateXYZ")
        link(attr.outputs["Vector"], sep.inputs[0])
        if name == "rose":
            pigment = tint(pigment, (0.83, 0.35, 0.47), sep.outputs[0])
        if name == "dahlia":
            pigment = tint(pigment, (0.99, 1.4, 0.48), sep.outputs[0])
        if name == "lily":
            mix = node("MixRGB")
            mix.inputs[1].default_value = (0.17, 0.28, 0.044, 1.0)
            saturation = node("Math")
            saturation.operation = "POWER"
            saturation.inputs[1].default_value = 0.43
            link(sep.outputs[1], saturation.inputs[0])
            link(saturation.outputs[0], mix.inputs[0])
            link(pigment, mix.inputs[2])
            pigment = mix.outputs[0]
        link(pigment, shader.inputs["Base Color"])
        bump = node("Bump")
        bump.inputs[0].default_value = 0.33
        bump.inputs["Distance"].default_value = 0.0018 if flower else 0.0025
        link(relief, bump.inputs["Height"])
        link(bump.outputs[0], shader.inputs["Normal"])
        if flower:
            shader.inputs["Sheen Weight"].default_value = 0.062
            shader.inputs["Sheen Roughness"].default_value = 0.70
        translucent = node("BsdfTranslucent")
        link(pigment, translucent.inputs[0])
        mix = node("MixShader")
        mix.inputs[0].default_value = 0.26 if flower else 0.18
        link(shader.outputs[0], mix.inputs[1])
        link(translucent.outputs[0], mix.inputs[2])
        link(mix.outputs[0], output.inputs[0])
    else:
        colors = {
            "stem": (0.061, 0.156, 0.03),
            "thorn": (0.146, 0.045, 0.016),
            "pollen": (0.46, 0.095, 0.009),
            "filament": (1, 0.79, 0.42),
            "stigma": (0.24, 0.075, 0.016),
            "pistil": (0.48, 0.61, 0.17),
        }
        col = np.array(colors[name])
        m = node("TexNoise")
        m.inputs["Scale"].default_value = 112 if name == "pollen" else 24
        m.inputs["Detail"].default_value = 4.0
        ramp = node("ValToRGB")
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[1].position = 0.74
        ramp.color_ramp.elements[0].color = (*(col * 0.38), 1.0)
        ramp.color_ramp.elements[1].color = (*(col * 1.72), 1.0)
        link(m.outputs[0], ramp.inputs[0])
        link(ramp.outputs[0], shader.inputs["Base Color"])
        b = node("Bump")
        b.inputs["Strength"].default_value = 0.7 if name == "pollen" else 0.26
        b.inputs["Distance"].default_value = 0.003
        link(m.outputs[0], b.inputs["Height"])
        link(b.outputs[0], shader.inputs["Normal"])
    return mat


def object_for(name, batches, mat, cache):
    def join(b):
        return np.ascontiguousarray(
            np.concatenate([obj[b].reshape(-1, obj[b].shape[-1]) for obj in batches]),
            dtype=np.float32,
        )

    points = join(0) * 0.01
    attribs = join(1)
    if name not in cache:
        faces = []
        offset = 0
        for pts, _ in batches:
            k, n, m, _ = pts.shape
            x = np.arange(k * n * m, dtype=np.int32).reshape(k, n, m)[:, :-1, :-1].ravel() + offset
            faces.append(np.stack((x, x + 1, x + 1 + m, x + m), axis=1))
            offset += k * n * m
        faces = np.concatenate(faces)
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(points))
        mesh.vertices.foreach_set("co", points.ravel())
        mesh.loops.add(faces.size)
        mesh.loops.foreach_set("vertex_index", faces.ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 4, dtype=np.int32))
        mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
        mesh.update()
        uv = mesh.uv_layers.new()
        uv.data.foreach_set("uv", np.ascontiguousarray(attribs[faces.ravel(), 1::-1]).ravel())
        mesh.attributes.new("development", "FLOAT_VECTOR", "POINT")
        ob = bpy.data.objects.new(name, mesh)
        mesh.materials.append(mat)
        bpy.context.collection.objects.link(ob)
        cache[name] = mesh
    mesh = cache[name]
    mesh.vertices.foreach_set("co", points.ravel())
    data = np.zeros_like(points)
    data[:, :2] = attribs[:, 2:]
    mesh.attributes["development"].data.foreach_set("vector", data.ravel())
    mesh.update()


def aim(ob, point):
    ob.rotation_euler = (Vector(point) - ob.location).to_track_quat("-Z", "Y").to_euler()


def light(name, loc, power, size, col):
    src = bpy.data.lights.new(name, "AREA")
    src.energy = power
    src.shape = "DISK"
    src.size = size
    src.color = col
    ob = bpy.data.objects.new(name, src)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    aim(ob, (0, 0, 1.8))


def studio(args, kind):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = args.samples
    sc.cycles.use_denoising = True
    sc.cycles.seed = 254
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 2
    sc.cycles.sample_clamp_indirect = 5
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.048
    if args.device != "CPU":
        devs = bpy.context.preferences.addons["cycles"].preferences
        devs.compute_device_type = args.device
        devs.get_devices()
        for d in devs.devices:
            d.use = d.type == args.device
        assert any(d.use for d in devs.devices)
        sc.cycles.device = "GPU"
        sc.cycles.denoiser = "OPTIX"
        sc.cycles.denoising_input_passes = "RGB"
        print("Rendering on", [d.name for d in devs.devices if d.use], flush=True)
    sc.cycles.adaptive_min_samples = 10
    sc.render.resolution_x = args.width
    sc.render.resolution_y = args.width * 9 // 16
    sc.render.resolution_percentage = 100
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.compression = 12
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    world = bpy.data.worlds.new("Garden studio")
    sc.world = world
    world.use_nodes = True
    w = world.node_tree
    bg = w.nodes["Background"]
    switch = w.nodes.new("ShaderNodeMixRGB")
    coords = w.nodes.new("ShaderNodeTexCoord")
    ray = w.nodes.new("ShaderNodeLightPath")
    bitmap = w.nodes.new("ShaderNodeTexImage")
    bitmap.image = bpy.data.images.load(str(args.maps / (kind + "_studio.png")))
    bitmap.extension = "EXTEND"
    w.links.new(coords.outputs["Window"], bitmap.inputs[0])
    w.links.new(ray.outputs[0], switch.inputs[0])
    switch.inputs[1].default_value = (0.14, 0.17, 0.21, 1.0)
    w.links.new(bitmap.outputs[0], switch.inputs[2])
    w.links.new(switch.outputs[0], bg.inputs[0])
    light("Softbox", (-2.65, -3.2, 5.5), 232, 3.15, (1.0, 0.91, 0.80))
    light("Window", (1.16, 2.5, 4.2), 308, 2.3, (1.0, 0.875, 0.69))
    light("Sky", (3.5, -2.0, 2.5), 79, 3.4, (0.76, 0.90, 1.0))
    light("Return", (-2.4, 1.7, 1.3), 95, 1.8, (0.78, 0.99, 1.0))
    cam = bpy.data.cameras.new("Portrait")
    ob = bpy.data.objects.new("Camera", cam)
    sc.collection.objects.link(ob)
    sc.camera = ob
    cam.lens = 74
    cam.clip_start = 0.01
    cam.clip_end = 100
    return sc


def shot(sc, A, i, k):
    from anthesis.camera import camera

    target, eye, width = camera(A, i, k)
    ob = sc.camera
    dist = width * ob.data.lens / 36
    ob.location = target + eye * dist
    aim(ob, target)
    ob.data.dof.use_dof = True
    ob.data.dof.focus_distance = dist - 0.09
    ob.data.dof.aperture_fstop = 10.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sim", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--frames")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--device", choices=["OPTIX", "CUDA", "CPU"], default="OPTIX")
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    c = json.loads((args.sim / "config.json").read_text())
    k = c["case"]
    A = dict(np.load(args.sim / "states.npz"))
    sc = studio(args, k)
    cache = {}
    mats = {}
    ids = (
        list(map(int, args.frames.split(",")))
        if args.frames
        else range(args.start, c["frames"], args.stride)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).parent
    files = (
        [src / x for x in ["geometry.py", "model.py", "camera.py", "studio.py"]]
        + [args.sim / "config.json", args.sim / "states.npz"]
        + sorted(args.maps.glob("*.png"))
    )
    record = dict(
        blender=bpy.app.version_string,
        device=args.device,
        width=args.width,
        samples=args.samples,
        frames=c["frames"],
        source={p.name: digest(p) for p in files},
    )
    meta = args.out / "render.json"
    if meta.exists() and json.loads(meta.read_text()) != record:
        raise ValueError("Render settings changed")
    tmp = meta.with_suffix(".%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(meta)
    for i in ids:
        dest = args.out / f"{i:04d}.png"
        if dest.exists():
            continue
        tic = time.perf_counter()
        parts = botanical(c, A, i)
        for name, b in parts.items():
            if name not in mats:
                mats[name] = polymer(name, args.maps)
            object_for(name, b, mats[name], cache)
        shot(sc, A, i, k)
        temp = dest.with_suffix(".tmp.png")
        sc.render.filepath = str(temp.resolve())
        bpy.ops.render.render(write_still=True)
        temp.replace(dest)
        print("Frame", k, i, round(time.perf_counter() - tic, 3), flush=True)


if __name__ == "__main__":
    main()
