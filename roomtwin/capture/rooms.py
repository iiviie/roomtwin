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
import os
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
        self._pending = self.work / "pending.json"
        if self._pending.exists():                           # an earlier command was stopped while it exchanged files: finish that
            self._exchange()

    def write_together(self, jobs):
        """Write several files so that all of them change or none: [(path, write(open file))]. A stop at any moment leaves the old
        state, or, once everything is written, the new one (the next command finishes the exchange)."""
        try:
            for path, write in jobs:
                with open(f"{path}.next", "wb") as f:
                    write(f)
        except BaseException:
            for path, _ in jobs:
                Path(f"{path}.next").unlink(missing_ok=True)
            raise
        self.work.mkdir(parents=True, exist_ok=True)
        tmp = self._pending.with_suffix(".tmp"); tmp.write_text(json.dumps([str(Path(p).relative_to(self.root)) for p, _ in jobs])); os.replace(tmp, self._pending)
        self._exchange()

    def _exchange(self):
        for p in (self.root / q for q in json.loads(self._pending.read_text())):
            if Path(f"{p}.next").exists():
                os.replace(f"{p}.next", p)
        self._pending.unlink()

    def scene(self):
        return _read(self.room_json)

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
        tmp = self.capture_json.with_suffix(".tmp"); tmp.write_text(json.dumps({**self.report(), **kw}, indent=1, default=float) + "\n"); os.replace(tmp, self.capture_json)

    def need(self, *what):
        """Stop with the command to run when a file of an earlier step is missing."""
        new = "roomtwin new <photos> --out"; steps = dict(cams=new, shell=new, room_json=new, depth=new)
        for w in what:
            p = dict(cams=self.cams, shell=self.shell_path, room_json=self.room_json, depth=self.depth)[w]
            if not p.exists():
                raise SystemExit(f"{p} does not exist yet. First run:  {steps[w]} {self.root}")


def _read(p):
    return json.loads(p.read_text()) if p.exists() else None
