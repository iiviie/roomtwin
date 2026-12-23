"""What one view is worth right now, from room.json alone: THE number, for the Blender panel, the browser page and the plan. The same two scorers and the same rule as in the search."""
import re
from ..compose import score_view
from ..light import prepare, staged
from ..light.advise import Search, fixes
from .lights import glass, reflected

ENOUGH = 85                                        # above this nobody needs to be told what is wrong with a half


def light_of(J, view):
    """The light half: (points, the search it comes from, does the ring light show in a mirror or a black screen? That costs points, here as in the plan)"""
    lab = prepare(staged(J, view)); q = Search(lab, view); b = q.now; off = reflected(b, glass(lab, {e["id"] for e, w in zip(b.entries, b.w) if e["kind"] == "window" and w > 0})); return max(b.total - off, 0.), q, off > 0


def rate(J, view, height=180):
    """view: a shot of room.json or a camera somebody placed. height: rows of the little picture the frame is judged on; 90 takes a third of the time and is mostly within one point.
    -> {"score", "scores": {"frame", "light"}, "good": [up to 3 sentences], "bad": [what else spoils it], "fix": the most useful thing to do, or "", "rejected": why it is no picture at all, or None, "lux", "shot"}"""
    from .words import cap
    f = score_view(J, view, height=height); lit, q, ring = light_of(J, view); frame = f["total"]; say = lambda L: [cap(t.rstrip(".")) + "." for t in L]
    dark = ["The ring light shows as a white circle in a mirror or a dark screen: move it sideways"] * ring + (q.now.faults()[:2] if lit < ENOUGH else []); switch = [re.sub(r"\. .*Score (\d+) → (\d+)\.$", r" (light \1 → \2)", t) for t in (fixes(q, 1) if lit < ENOUGH and not ring else [])]
    todo = [say(f["fix"]), say(switch + dark)]; first, then = todo if frame <= lit or f["rejected"] else todo[::-1]; todo = first + then
    return {"score": round(float((frame * lit) ** .5), 1), "scores": {"frame": round(float(frame), 1), "light": round(float(lit), 1)}, "good": [] if f["rejected"] else say(f["why"][:2] + (q.now.strengths()[:1] if lit > 60 else [])), "bad": todo[1:4], "fix": (todo or [""])[0],
            "rejected": f["rejected"], "lux": round(float(q.now.terms()[1]["lux"])), "shot": f["shot"]}


def advise(J, view, when=None):
    """light.advise, with every set-up judged as a whole picture: "points" next to its light "score". Light alone would also praise a place where a lamp stands in front of the lens.
    What spoils the picture or is no better than the lamps as they are now is left out. view: its preset is the light as it is now. "now" gets "points" too."""
    from .. import light, spec
    A = light.advise(J, view, when); seats = {o["id"] for o in J.get("objects", []) if spec.is_seat(o)}

    def points(r):
        v = {**view, **r.get("view", {}), "preset": "_"}
        if "view" in r: v["moves"] = {i: m for i, m in (v.get("moves") or {}).items() if i not in seats}      # the chair comes along by itself
        return rate({**J, "light_presets": {**J.get("light_presets", {}), "_": r["preset"]}}, v)
    now = rate(J, view); A["now"]["points"] = now["score"]; L = []
    for r in A["ladder"]:
        q = points(r)
        if not q["rejected"] and q["score"] > now["score"] + 1: L.append({**r, "points": q["score"]})
    return {**A, "ladder": L}
