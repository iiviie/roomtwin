"""Render settings that were measured in this folder (see docs/research/blender-workflow.md), shot switching, metering."""
import json, math, os, tempfile, time
import bpy
from . import phone, scene as S, subject, units


def gpu_cycles():
    p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "METAL"; p.refresh_devices()
    for d in p.devices: d.use = d.type == "METAL"


def settings(sc, engine="EEVEE", samples=None):
    """EEVEE = what the owner sees while flying around; CYCLES = the honest picture (real bounces)."""
    r = sc.render
    if engine.startswith("CYC"):
        r.engine = "CYCLES"; gpu_cycles(); S.set_ambient(sc, False); c = sc.cycles; c.device = "GPU"; c.samples = samples or 96; c.use_adaptive_sampling = True; c.adaptive_threshold = .012
        c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.denoising_use_gpu = True; c.denoising_quality = "HIGH"; c.denoising_prefilter = "ACCURATE"      # FAST smears wood grain and thin edges like oil paint
        c.max_bounces = 10; c.diffuse_bounces = 4; c.glossy_bounces = 3; c.transmission_bounces = 8; c.transparent_max_bounces = 8
        c.sample_clamp_indirect = 4; c.caustics_reflective = c.caustics_refractive = False; c.blur_glossy = 1.0; r.use_persistent_data = True
    else:
        r.engine = "BLENDER_EEVEE"; S.set_ambient(sc, True); e = sc.eevee; e.taa_render_samples = samples or 32; e.taa_samples = 16
        e.use_raytracing = True; e.ray_tracing_method = "SCREEN"; o = e.ray_tracing_options; o.resolution_scale = "2"; o.trace_max_roughness = .5
        e.use_fast_gi = True; e.fast_gi_method = "GLOBAL_ILLUMINATION"; e.fast_gi_resolution = "2"; e.fast_gi_distance = 0; e.fast_gi_ray_count = 3; e.fast_gi_step_count = 12
        e.use_shadows = True; e.shadow_ray_count = 2; e.shadow_step_count = 6; e.use_shadow_jitter_viewport = True; e.light_threshold = .002


def goto(sc, shot, long_side=None):
    """Make `shot` the live view: camera, frame shape, light preset, subject position."""
    sc.camera = shot; phone.apply_aspect(sc, shot.data.get("rt_aspect", "16:9"), long_side or max(sc.render.resolution_x, sc.render.resolution_y))
    if shot.get("rt_preset"): S.apply_preset(sc, shot["rt_preset"])
    if shot.get("rt_subject") and bpy.data.objects.get("Subject"):
        q = json.loads(shot["rt_subject"]); o = bpy.data.objects["Subject"]; o.location = S.p_z(q["pos"]); o.rotation_euler.z = math.radians(q["yaw_deg"])
        subject.set_pose(o, q.get("pose"), q.get("seat_h"))
        S.bring_chair(sc)
    for m in sc.timeline_markers:
        if m.camera == shot: sc.frame_set(m.frame)
    bpy.context.view_layer.update()


def render(sc):
    """Render through the current camera. Blender switches to the camera of the last timeline marker (= a shot) when a render starts, so the markers step
    aside for a camera that is not a shot: one of the photos', or one the owner made."""
    cam, keep = sc.camera, [(m.name, m.frame, m.camera) for m in sc.timeline_markers]; sc.timeline_markers.clear(); bpy.ops.render.render(write_still=True)
    for n, f, c in keep: sc.timeline_markers.new(n, frame=f).camera = c
    sc.camera = cam      # a new marker switches at once


def still(sc, path, quality=92):
    im = sc.render.image_settings
    try: im.media_type = "IMAGE"
    except Exception: pass
    im.file_format = "PNG" if path.endswith(".png") else "JPEG"; im.quality = quality; sc.render.filepath = path; render(sc); return path


def picture(path, shot=None, engine="EEVEE", samples=None, long_side=1280):
    """One finished still; shot = name or camera object."""
    sc = bpy.context.scene; goto(sc, bpy.data.objects[shot] if isinstance(shot, str) else shot or sc.camera, long_side); settings(sc, engine, samples)
    return still(sc, os.path.abspath(path))


def linear_pixels(sc, w, engine="EEVEE", samples=4):
    """Tiny scene-linear render of the current camera -> (rgb rows, w, h). Restores the settings it touched."""
    r, im = sc.render, sc.render.image_settings; keep = (r.resolution_x, r.resolution_y, r.filepath, r.engine, im.file_format, sc.eevee.taa_render_samples)
    k = w / max(r.resolution_x, r.resolution_y); r.resolution_x, r.resolution_y = max(8, round(r.resolution_x * k)), max(8, round(r.resolution_y * k))
    settings(sc, engine, samples); im.file_format = "OPEN_EXR"; r.filepath = os.path.join(tempfile.gettempdir(), f"rt_meter_{os.getpid()}.exr"); render(sc)
    i = bpy.data.images.load(r.filepath, check_existing=False); px = list(i.pixels); W, H = i.size; bpy.data.images.remove(i); os.remove(r.filepath)
    r.resolution_x, r.resolution_y, r.filepath, r.engine, im.file_format, sc.eevee.taa_render_samples = keep
    return px, W, H


def meter(sc, w=96, engine="EEVEE", samples=4, target=.27, face_weight=.5):
    """Exposure like a phone: half the weight on the face (phones meter on faces), half on the whole frame, highlights capped.
    Measured on this project's phone photos: mean scene brightness .29 to .40 of white, much brighter than the textbook .18."""
    from bpy_extras.object_utils import world_to_camera_view
    px, W, H = linear_pixels(sc, w, engine, samples); Y = [.2126 * px[i] + .7152 * px[i + 1] + .0722 * px[i + 2] for i in range(0, len(px), 4)]
    mean = math.exp(sum(math.log(max(min(y, 50), 1e-4)) for y in Y) / len(Y)); s = bpy.data.objects.get("Subject"); face = None
    if s and not s.hide_render and "kp_head" in s.data:
        p = world_to_camera_view(sc, sc.camera, s.matrix_world @ S.Vector(s.data["kp_head"])); q = world_to_camera_view(sc, sc.camera, s.matrix_world @ S.Vector(s.data["kp_head_top"]))
        rad = max(1, abs(q.y - p.y) * H * .8)
        if 0 < p.x < 1 and 0 < p.y < 1 and p.z > 0:
            v = [Y[j * W + i] for j in range(H) for i in range(W) if (i - p.x * W) ** 2 + (j - p.y * H) ** 2 <= rad * rad]
            if v: v.sort(); face = v[len(v) // 2]
    e = units.auto_exposure(mean, target)
    if face: e = (1 - face_weight) * e + face_weight * units.auto_exposure(face, .26)
    Y.sort(); caps = [units.auto_exposure(Y[int(q * len(Y))], top) for q, top in ((.98, 4.0), (.90, 1.2)) if Y[int(q * len(Y))] > 0]
    return min(e, *caps) if caps else e     # at most 2 % of the frame beyond 4x white; the brightest tenth (pale walls) stays around white, which Filmic shows as light but not burnt out


def meter_presets(sc, engine="CYCLES", samples=8):
    """Store one exposure per light preset, measured from the first shot that uses it."""
    P = json.loads(sc["rt_presets"]); keep = sc.get("rt_preset"); cam = sc.camera
    shots = [o for o in bpy.data.collections["Shots"].objects]
    for n in P:
        shot = next((o for o in shots if o.get("rt_preset") == n), cam); t = time.time(); goto(sc, shot); S.apply_preset(sc, n); P[n]["exposure"] = round(meter(sc, engine=engine, samples=samples), 2)
        print(f"METER {n}: exposure {P[n]['exposure']} (EV100 {5 - P[n]['exposure']:.1f}) in {time.time() - t:.2f} s")
    sc["rt_presets"] = json.dumps(P); goto(sc, cam, 1920); S.apply_preset(sc, keep or next(iter(P)))


def default_view(sc):
    """What the owner sees when the file opens: through the camera, rendered, sidebar open (its tab cannot be preset)."""
    settings(sc, "EEVEE")
    for scr in bpy.data.screens:
        for ar in scr.areas:
            if ar.type != "VIEW_3D": continue
            sp = ar.spaces[0]; sp.region_3d.view_perspective = "CAMERA"; sp.shading.type = "RENDERED"; sp.shading.use_scene_lights_render = sp.shading.use_scene_world_render = True
            sp.show_region_ui = True; sp.lock_camera = False; sp.overlay.show_floor = sp.overlay.show_axis_x = sp.overlay.show_axis_y = False; sp.lens = 30; sp.clip_start = .02
            sp.overlay.show_relationship_lines = False; sp.overlay.show_extras = True
