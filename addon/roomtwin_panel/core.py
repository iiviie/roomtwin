"""Where the panel finds roomtwin: copied into the extension by build_extension.sh, or the repository this file lies in."""
import os, pathlib, sys
import bpy

HERE = pathlib.Path(__file__).resolve().parent
if (HERE / "roomtwin").is_dir():
    CODE = HERE
    from .roomtwin.blend import overlay, phone, rendering as RR, scene as S, stage, state, timeline, window
    from .roomtwin import spec
else:
    CODE = HERE.parents[1]; sys.path.insert(0, str(CODE))
    from roomtwin.blend import overlay, phone, rendering as RR, scene as S, stage, state, timeline, window
    from roomtwin import spec


def direct():
    """The planner's bookkeeping (writing a plan into a list of shots). Loaded when first needed: it takes a third of a second."""
    import importlib
    return importlib.import_module(spec.__name__.rsplit(".", 1)[0] + ".direct")


def project_python():
    """The Python of the project (folder .venv), which can search for shots. None when it is not there."""
    f = HERE / "project.txt"; homes = [os.environ.get("ROOMTWIN_HOME"), f.read_text().strip() if f.exists() else None, str(CODE)]
    return next((str(p) for h in homes if h for p in (pathlib.Path(h) / ".venv/bin/python", pathlib.Path(h) / ".venv/Scripts/python.exe") if p.exists()), None)


def blender_python():
    """The Python inside Blender: has numpy, so it can count points, but not search."""
    v = f"python{sys.version_info[0]}.{sys.version_info[1]}"; return next((str(p) for p in (pathlib.Path(sys.prefix) / "bin" / v, pathlib.Path(sys.prefix) / "bin/python.exe", pathlib.Path(sys.executable)) if p.exists() and p.name.lower().startswith("python")), None)


def shots():
    c = bpy.data.collections.get("Shots"); return [o for o in c.objects if o.type == "CAMERA"] if c else []


def lamps(sc): return sorted((o for o in sc.objects if o.get("rt_role") == "fixture"), key=lambda o: (o["rt_kind"] == "window", o.name))
def has_photos(): c = bpy.data.collections.get("Photo cameras"); return bool(c and c.objects)
