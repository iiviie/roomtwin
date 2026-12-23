"""The timeline as a list of shots: frame 1 = shot 1. The arrow keys step through them."""
import bpy


def jump(sc, cam):
    """Move the timeline to the frame of this shot, if it has one."""
    f = next((m.frame for m in sc.timeline_markers if m.camera == cam), None)
    if f is not None and sc.frame_current != f: sc.frame_set(f)
