"""One room on disk. Every step takes a Room, so rooms made by `roomtwin new` and the older room1 look the same.

    room = Room("rooms/x")            # or Room("x"), Room("room1")
    room.views()                      # {name: View} with depth loader (roomtwin.views)
    room.shell(), room.answers()      # parsed JSON or None

    rooms/x/cams.json      cameras in the metric frame                                     may go into git
    rooms/x/shell.json     walls, ceiling, openings with evidence                           may go into git
    rooms/x/room.json      THE result: empty after `new`, furnished after `objects`         may go into git
    rooms/x/capture.json   where the scale comes from, expected error, checks, timings      may go into git
    rooms/x/answers.json   what was read off the photos (roomtwin.capture.tasks)            may go into git: names, pixels
    rooms/x/private/       photos, task sheets with crops, overlays                         never in git
    rooms/x/work/          network outputs, depth maps, room.blend                          never in git
"""
from __future__ import annotations
import json
from pathlib import Path

from ..views import load_views, scene_paths


def say(msg=""):
    """Print, with paths below the present folder made short."""
    print(str(msg).replace(f"{Path.cwd()}/", ""), flush=True)


class Room:
    def __init__(self, scene):
        self.paths = scene_paths(scene)
        self.name, self.root, self.legacy = self.paths["name"], self.paths["root"], self.paths["legacy"]
        for k in ("images", "cams", "recon", "mono", "depth", "transform"):
            setattr(self, k, self.paths[k])
        self.shell_path = self.paths["shell"]
        self.room_json = self.root / "room.json"
        self.capture_json = self.root / "capture.json"
        self.answers_path = self.root / "answers.json"
        self.tasks = self.root / "private/tasks"
        self.overlays = self.root / "private/overlays"
        self.work = self.root / "work"

    def views(self, **kw):
        return load_views(self.root if not self.legacy else self.name, **kw)

    def shell(self):
        return _read(self.shell_path)

    def answers(self):
        return _read(self.answers_path)

    def report(self):
        return _read(self.capture_json) or {}

    def note(self, **kw):
        """Merge results of a step into capture.json."""
        self.root.mkdir(parents=True, exist_ok=True)
        self.capture_json.write_text(json.dumps({**self.report(), **kw}, indent=1, default=float) + "\n")

    def need(self, *what):
        """Stop with the command to run when a file of an earlier step is missing."""
        steps = dict(cams="roomtwin new <photos> --out", shell="roomtwin new <photos> --out", room_json="roomtwin objects",
                     depth="roomtwin new <photos> --out")
        for w in what:
            p = dict(cams=self.cams, shell=self.shell_path, room_json=self.room_json, depth=self.depth)[w]
            if not p.exists():
                raise SystemExit(f"{p} does not exist yet. First run:  {steps[w]} {self.root}")


def _read(p):
    return json.loads(p.read_text()) if p.exists() else None
