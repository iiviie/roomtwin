"""The "Room" tab of the 3D view's sidebar (key N): choose a shot, see what it is worth while you move the phone, set up light and yourself, take the picture.

  core.py   finds the roomtwin code and Python          live.py   live points and long jobs, both in processes of their own: Blender never waits for them
  ops.py    what the buttons do                         ui.py     what the panel shows, and what is drawn over the picture
What people make here is kept in the .blend as plain custom properties on cameras and lamps, so the file also makes sense without this add-on.
Runs as an extension (addon/build_extension.sh) or straight from the repository:   blender room.blend --python addon/roomtwin_panel/__init__.py"""
if __name__ == "__main__":
    import importlib.util, sys
    _s = importlib.util.spec_from_file_location("roomtwin_panel", __file__); _m = importlib.util.module_from_spec(_s); sys.modules["roomtwin_panel"] = _m; _s.loader.exec_module(_m); _m.register()
else:
    from . import core, live, ops, ui

    def register():
        ops.register(); ui.register(); core.timeline.register(); live.register()      # timeline: the arrow keys show whole shots, with light, exposure, person and moved things

    def unregister():
        live.unregister(); core.timeline.unregister(); ui.unregister(); ops.unregister()
