"""Optional: let the `claude` command answer the task sheets by itself (`roomtwin objects --auto`). OFF by default: it sends the
sheets, which are photos of a private home, to Anthropic under the owner's own login. A Claude Code session that is asked to
do the task does the same thing with the owner watching; that is the normal way."""
from __future__ import annotations
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

from . import tasks as T

XY = {"type": "array", "minItems": 2, "maxItems": 3, "items": {"type": ["number", "string"]}}
OBJECT = {"type": "object", "required": ["id"], "properties": {
    "id": {"type": "string"}, "kind": {"type": "string", "enum": list(T.KINDS)}, "name": {"type": "string"}, "on": {"type": "string"},
    "against_wall": {"type": "boolean"}, "movable": {"type": "boolean"}, "look": {"type": "string"}, "tidy": {"type": "string", "enum": ["remove"]},
    "tags": {"type": "array", "items": {"type": "string", "enum": list(T.TAGS)}}, "attrs": {"type": "object"},
    "boxes": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}},
    "points": {"type": "object", "additionalProperties": {"type": "object", "additionalProperties": XY}}}}
SCHEMA = {"type": "object", "required": ["objects"], "properties": {"objects": {"type": "array", "items": OBJECT}}}


def claude(prompt, folder, model, timeout=1500):
    if not shutil.which("claude"):
        raise SystemExit("--auto needs the Claude Code command line (`claude`), which is not installed.")
    r = subprocess.run(["claude", "-p", prompt, "--model", model, "--tools", "Read", "--allowedTools", "Read", "--safe-mode", "--strict-mcp-config",
                        "--no-session-persistence", "--output-format", "json", "--json-schema", json.dumps(SCHEMA)],
                       cwd=folder, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    try:
        d = json.loads(r.stdout)
    except json.JSONDecodeError:
        d = dict(is_error=True, result=(r.stdout + r.stderr)[-400:])
    if d.get("is_error") or not d.get("structured_output"):
        why = str(d.get("result"))[:300]
        login = " Run  claude auth login  first." if "auth" in why.lower() or "login" in why.lower() or "api key" in why.lower() else ""
        raise SystemExit(f"The claude command did not answer: {why}.{login}\nNothing was changed. Without --auto a Claude Code session can fill in the sheets.")
    return d["structured_output"]["objects"]


def answer(room, folder, model, round_):
    task = json.loads((folder / "task.json").read_text())
    ask = "Read README.md and task.json in this folder, then look at the sheets (JPEG files) with the Read tool. Do not write files: return the \"objects\" part of the answers. "
    if round_ == "inventory":
        jobs = [ask + "Look at every sheet."]
    else:
        ids = [o["id"] for o in task.get("objects", [])] or sorted({q["id"] for q in task["items"]})
        jobs = [ask + f"Do only the object \"{i}\": look at all its sheets and return one entry with id and points for every photo of it"
                      f"{' that is listed; give all points of those photos again' if round_ == 'recheck' else ''}." for i in ids]
    print(f"      asking claude ({model}) {len(jobs)} question{'s' * (len(jobs) > 1)}, a few minutes ...", flush=True)
    with ThreadPoolExecutor(3) as ex:
        got = [o for objs in ex.map(lambda p: claude(p, folder, model), jobs) for o in objs]
    A = room.answers() or {"schema": T.SCHEMA, "read_by": f"claude -p, {model}", "objects": []}
    merge(A, got)
    room.answers_path.write_text(json.dumps(A, indent=1))


def merge(A, got):
    """New entries are added; points of known ones are replaced photo by photo."""
    have = {o["id"]: o for o in A["objects"]}
    for o in got:
        if o["id"] not in have:
            A["objects"].append(o); have[o["id"]] = o
        elif o.get("points") is not None:                    # {} = looked, nothing readable
            have[o["id"]].setdefault("points", {}).update(o["points"])
    return A
