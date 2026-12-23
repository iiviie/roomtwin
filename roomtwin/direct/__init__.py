"""Plans complete shots: where the phone goes, where you go, which lamps are on, what to clear away first. docs/direct.md

    plan(J, group=None, when="night", aspect="16:9", k=6, wish=None)   -> {"shots": [...], "light_presets": {...}, "note": str}
    write(J, plan)                                                    puts them into J; what people made by hand stays
    save(path, plan)                                                  the same for a file, and for the parts it is built from
    improve(J, view, when)                                            a camera somebody placed: its score, what is good, the changes that help most, the improved shot
    rate(J, view)                                                     only its score, with reasons, in a few hundredths of a second: for live numbers while somebody moves the camera
"""
import copy, json, pathlib
from .. import spec

BY = "direct"
GROUPS = {"talk": ("MCU", "MS"), "desk": ("MS",), "wide": ("WS",), "detail": ("BROLL",)}

from . import words                                # noqa: E402
from .rate import rate                             # noqa: E402


def improve(J, view, when="night", threads=3):
    """What helps a camera that stands already: better.py. Like plan it needs numba, which Blender's own Python does not have; rate works everywhere."""
    from .better import improve as f
    return f(J, view, when, threads)


def plan(J, group=None, when="night", aspect="16:9", k=6, wish=None, threads=3, seed=0, say=None):
    """The k best clearly different shots, best first. group: "talk" (to the camera), "desk" (working at the desk), "wide" (you in the room), "detail" (a thing, nobody in it), None = a mix.
    wish: as in compose.find_shots. Frame, light and clearing up are decided together."""
    if group is not None and group not in GROUPS: raise ValueError(f"group {group!r} is not known; possible: {', '.join(GROUPS)}")
    if when not in ("day", "night"): raise ValueError(f'when {when!r} is not known; possible: "day", "night"')
    from .search import Director
    D = Director(J, when, aspect, wish, threads, group, seed); found = D.run(k, say); shots, presets, names = [], {}, set()
    for f in found:
        s, p = entry(D, f, names); shots.append(s); presets[s["preset"]] = p
    note = f"{len(shots)} shots for {'the day' if when == 'day' else 'the evening'}. The score counts frame and light alike: a fine frame in bad light is a bad shot." if shots else "Nothing works" + (f" with {wish}: ask for less" if wish else ": there is no free place for both you and the phone") + "."
    return {"shots": shots, "light_presets": presets, "note": note, "when": when, "aspect": aspect, "group": group}


def entry(D, f, names):
    """A finished find as (shot, light preset) for room.json."""
    shot, b, R = f["shot"], f["setup"], f["R"]; base = name = (f.get("title") or words.title(D, f)) + (", upright" if D.F.tans[0, 0] < D.F.tans[0, 1] else "") + (", by day" if D.when == "day" else ""); n = 1
    while name in names: n += 1; name = f"{base} ({n})"
    names.add(name); title, because, guides = words.idea(f); why, but = words.reasons(D, f); p = b.preset(why=why[-1:]); p.update(name=name, by=BY); exposure = p.pop("exposure", None)
    keep = {k: v for k, v in shot.items() if k not in ("dress", "preset", "name")}
    return {"name": name, **keep, "preset": name, **({"exposure": exposure} if exposure is not None else {}), "score": round(f["total"]), "scores": {"frame": round(R["total"]), "light": round(f["light"])}, "steady": round(f["steady"], 1), "dress": shot["dress"],
            "idea": {"name": title, "why": because, "guides": guides}, "steps": words.steps(D, f), "why": why, "but": but, "group": f["group"], "when": D.when, "by": BY}, p


def write(J, p):
    """J (changed and returned) with the plan in it. Older generated shots for the same time of day, picture shape and group make room; shots and presets made by hand are never touched."""
    old = lambda s: s.get("by") == BY and s.get("when") == p["when"] and s.get("aspect", "16:9") == p["aspect"] and p["group"] in (None, s.get("group")); gone = {s["preset"] for s in J.get("shots", []) if old(s)}; J["shots"] = [s for s in J.get("shots", []) if not old(s)]; L = J.setdefault("light_presets", {})
    for n in gone - {s.get("preset") for s in J["shots"]}:
        if L.get(n, {}).get("by") == BY: del L[n]
    taken = {s["name"] for s in J["shots"]} | set(L)
    for s in p["shots"]:
        s = copy.deepcopy(s); n = s["name"]; i = 2
        while s["name"] in taken: s["name"] = f"{n} ({i})"; i += 1
        taken.add(s["name"]); L[s["name"]] = {**copy.deepcopy(p["light_presets"][n]), "name": s["name"]}; s["preset"] = s["name"]; J["shots"].append(s)
    return J


def save(path, plans):
    """Write plans into rooms/x/room.json. A room that roomtwin.fit builds from rooms/x/parts/ gets them as a part too, so that building it again keeps them."""
    path = pathlib.Path(path); J = json.loads(path.read_text()); plans = [plans] if isinstance(plans, dict) else plans
    for p in plans: write(J, p)
    spec.save(J, path); parts = path.parent / "parts"
    if parts.is_dir():
        part = {"note": "Shots planned by roomtwin.direct (python -m roomtwin.direct rooms/x/room.json --write), written again by every run.", "shots": [s for s in J["shots"] if s.get("by") == BY], "light_presets": {n: q for n, q in J["light_presets"].items() if q.get("by") == BY}}; (parts / "zz_direct.json").write_text(json.dumps(part, indent=1) + "\n")
    return J
