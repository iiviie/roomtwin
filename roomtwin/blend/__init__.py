"""room.json -> a usable Blender 5.2 scene. Everything but units.py and phone.py needs Blender's own Python (bpy)."""


def build(J, **options):
    """dict or path of a room.json -> {id: Blender object}. Options: see scene.build."""
    from . import scene
    return scene.build(J, **options)


def render(path, shot=None, engine="EEVEE", samples=None, long_side=1280):
    """One still of a shot (name or camera object; default: the current camera)."""
    from . import rendering as RR
    return RR.picture(path, shot, engine, samples, long_side)


def export_glb(path, bake=False):
    from . import export_web
    return export_web.export(path, bake)
