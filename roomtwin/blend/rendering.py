"""Render settings that were measured in this folder (see docs/research/blender-workflow.md), shot switching, metering."""
import json, math, os, tempfile, time
import bpy
import numpy as np
from . import bounce, phone, scene as S, stage, timeline, units, window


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
        r.engine = "BLENDER_EEVEE"; S.set_ambient(sc, True); e = sc.eevee; e.taa_render_samples = samples or 48; e.taa_samples = 32
        e.use_raytracing = True; e.ray_tracing_method = "SCREEN"; o = e.ray_tracing_options; o.resolution_scale = "2"; o.trace_max_roughness = .25      # rougher things take their reflections from the baked light
        e.use_fast_gi = True; e.fast_gi_method = "GLOBAL_ILLUMINATION"; e.fast_gi_resolution = "2"; e.fast_gi_distance = 0; e.fast_gi_ray_count = 3; e.fast_gi_step_count = 12
        e.use_shadows = True; e.shadow_ray_count = 1; e.shadow_step_count = 6; e.use_shadow_jitter_viewport = True; e.light_threshold = .002


def goto(sc, shot, long_side=None):
    """Make `shot` the live view, exactly as it was planned (stage.show), and move the timeline to it."""
    stage.show(sc, shot, long_side); timeline.jump(sc, shot); bpy.context.view_layer.update(); window.fit(sc)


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


def tiny(sc, w, engine, samples=None):
    """Settings for a picture that is only measured, never shown. Cycles on the CPU without denoiser: at this size the GPU spends its time on getting ready.
    (64 px, 32 samples: within 0.12 stop of 512 samples, 0.4 to 0.6 s a view against 1.7 to 2.2 s with the settings for stills.)"""
    r, c, e, k = sc.render, sc.cycles, sc.eevee, w / max(sc.render.resolution_x, sc.render.resolution_y)
    q = [(r, "resolution_x", max(8, round(r.resolution_x * k))), (r, "resolution_y", max(8, round(r.resolution_y * k))), (r, "filepath", os.path.join(tempfile.gettempdir(), f"rt_meter_{os.getpid()}.exr")), (r.image_settings, "file_format", "OPEN_EXR")]
    if engine.startswith("CYC"): q += [(r, "engine", "CYCLES"), (r, "threads_mode", "FIXED"), (r, "threads", 3), (r, "use_persistent_data", False), (c, "device", "CPU"), (c, "samples", samples or 32), (c, "use_denoising", False), (c, "use_adaptive_sampling", False), (c, "diffuse_bounces", 4), (c, "max_bounces", 6), (c, "sample_clamp_indirect", 4), (c, "caustics_reflective", False), (c, "caustics_refractive", False)]
    else: q += [(r, "engine", "BLENDER_EEVEE"), (e, "taa_render_samples", samples or 6)]
    return q


def linear_pixels(sc, w=64, engine="CYCLES", samples=None):
    """Tiny scene-linear render of the current camera -> (h, w, 3), top row first. Every setting is put back."""
    try: sc.render.image_settings.media_type = "IMAGE"
    except Exception: pass
    q = tiny(sc, w, engine, samples); keep = [(o, n, getattr(o, n)) for o, n, _ in q]
    for o, n, v in q: setattr(o, n, v)
    S.set_ambient(sc, not engine.startswith("CYC"))
    try: render(sc); i = bpy.data.images.load(sc.render.filepath, check_existing=False); W, H = i.size; px = np.empty(W * H * 4, np.float32); i.pixels.foreach_get(px); bpy.data.images.remove(i); os.remove(sc.render.filepath)
    finally:
        for o, n, v in keep: setattr(o, n, v)
        S.set_ambient(sc, sc.render.engine != "CYCLES")
    return px.reshape(H, W, 4)[::-1, :, :3]


def expose(sc, px, target=.27, face_weight=.5):
    """Exposure for a scene-linear picture, like a phone: half the weight on the face (phones meter on faces), half on the whole frame, highlights capped.
    Measured on this project's phone photos: mean scene brightness .29 to .40 of white, much brighter than the textbook .18. viewer/gl.js follows the same rule."""
    from bpy_extras.object_utils import world_to_camera_view as wv
    Y = px @ (.2126, .7152, .0722); H, W = Y.shape; e = units.auto_exposure(float(np.exp(np.log(np.clip(Y, 1e-4, 50)).mean())), target); s = S.person()
    if s and not s.hide_render and "kp_head" in s.data:
        p, q = (wv(sc, sc.camera, S.world(s) @ S.Vector(s.data[k])) for k in ("kp_head", "kp_head_top")); rad = max(1, abs(q.y - p.y) * H * .8); jj, ii = np.mgrid[0:H, 0:W]; v = Y[(ii + .5 - p.x * W) ** 2 + (jj + .5 - (1 - p.y) * H) ** 2 <= rad * rad]
        if v.size and p.z > 0 and 0 < p.x < 1 and 0 < p.y < 1: e = (1 - face_weight) * e + face_weight * units.auto_exposure(float(np.median(v)), .26)
    Y = np.sort(Y.ravel()); return float(min([e] + [units.auto_exposure(y, top) for y, top in ((Y[int(.98 * Y.size)], 4.0), (Y[int(.90 * Y.size)], 1.2)) if y > 0]))      # at most 2 % of the frame beyond 4x white; the brightest tenth (pale walls) stays around white, which Filmic shows as light but not burnt out


def meter(sc, w=64, engine=None, samples=None, target=.27, face_weight=.5):
    """Exposure for the view as it is now. engine: Cycles is honest; EEVEE, when that is the live view, does not have to start another renderer."""
    return expose(sc, linear_pixels(sc, w, engine or sc.render.engine, samples), target, face_weight)


def meter_shots(sc, only=None):
    """One exposure per shot and photo camera, measured with its own light set-up, person and tidied things, and kept on the camera. A light set-up keeps the middle of its shots:
    what a view without an exposure of its own starts from. The same pictures say how strong the baked bounce light has to be (bounce.py). -> {camera name: exposure}"""
    t = time.time(); P = json.loads(sc.get("rt_presets", "{}")); cam = sc.camera; first = sc.get("rt_preset"); out, by, true, V = {}, {}, {}, bounce.volumes(sc); views = [o for o in sc.objects if o.get("rt_role") in ("shot", "photo") and (only is None or o.name in only)]
    for o in views:
        n = o.get("rt_preset") or first; stage.show(sc, o); bpy.context.view_layer.update(); px = linear_pixels(sc, engine="CYCLES"); o["rt_exposure"] = out[o.name] = round(expose(sc, px), 2); by.setdefault(n, []).append(out[o.name]); true.setdefault(n, []).append((o, px))
    for n in [n for n in P if n not in by] if cam and only is None else (): stage.show(sc, cam); S.apply_preset(sc, n); bpy.context.view_layer.update(); px = linear_pixels(sc, engine="CYCLES"); by[n] = [round(expose(sc, px), 2)]; true[n] = [(cam, px)]
    for n, v in by.items():
        if n in P: P[n]["exposure"] = sorted(v)[len(v) // 2]
        if n not in V: continue
        dark, lit = [], []
        for o, _ in true[n][:1]:
            stage.show(sc, o); S.apply_preset(sc, n); bpy.context.view_layer.update()
            for k, L in ((0., dark), (1., lit)): V[n]["rt_strength"] = k; L.append(linear_pixels(sc, engine="EEVEE"))
        V[n]["rt_strength"] = bounce.strength(dark, lit, [px for _, px in true[n][:1]])
    sc["rt_presets"] = json.dumps(P)
    if cam: goto(sc, cam)
    print(f"METER {len(out)} views and {len(P)} light set-ups in {time.time() - t:.1f} s: " + ", ".join(f"{k} {v:+.2f}" for k, v in out.items())); print("METER bounce strength " + ", ".join(f"{n}: {v['rt_strength']:.2f}" for n, v in V.items())); return out


def ready(sc, names):
    """Shots that were added to an open file: measure their bounced light and their exposure like make.py does (2 to 3 s each)."""
    L = [o for o in sc.objects if o.name in names]; bounce.bake(sc, [n for n in {o.get("rt_preset") for o in L} if n and n not in bounce.volumes(sc)]); return meter_shots(sc, names)


def default_view(sc):
    """What the owner sees when the file opens: shot 1 through the phone, rendered, no guides or outlines over it, nothing else in the window but the sidebar (window.py)."""
    L = [o for o in sc.objects if o.get("rt_role") == "shot"]; settings(sc, "EEVEE"); first = next((m.camera for m in sorted(sc.timeline_markers, key=lambda m: m.frame) if m.camera), None)
    if first in L: goto(sc, first)
    for o in bpy.context.selected_objects: o.select_set(False)
    window.layout(sc)
