"""Answers the questions of the Blender panel in a process of its own, so that Blender never has to wait:   python -m roomtwin.direct.helper

One JSON object per line comes in, one per line goes out, with the same "n":
  {"n": 1, "do": "rate", "room": {room.json}, "view": {...}, "light": {light set-up}, "fast": true}      the room is remembered: send it again only when it has changed
  {"n": 2, "do": "improve", "view": ..., "light": ..., "when": "night"}       {"n": 3, "do": "advise", ...}: the light alone       {"n": 4, "do": "plan", "when", "aspect", "group", "k"}
  -> {"n": 4, "part": .4, "say": "Choosing the lamps"} on the way, then {"n": 4, "answer": {...}} or {"n": 4, "error": "one sentence"}"""
import json, os, sys, traceback

NOW = "now"                                        # name of the light set-up that comes with the question
STAGES = (("frames", .30, "Weighing the lamps for the best frames"), ("light", .62, "Looking at what is worth clearing away"), ("chores", .72, "Measuring the finalists exactly"), ("exact", .98, "Done"))


def answer(q, J, say=lambda part, text: None):
    from roomtwin import direct
    do = q["do"]
    if do == "plan":
        say(.03, "Looking for good places in the whole room")
        def tick(t):
            for word, part, text in STAGES:
                if word in t: say(part, text)
        return direct.plan(J, q.get("group"), q.get("when", "night"), q.get("aspect", "16:9"), q.get("k", 6), say=tick)
    K = {**J, "light_presets": {**J.get("light_presets", {}), **({NOW: q["light"]} if q.get("light") else {})}}; v = q["view"]
    if do == "rate": return direct.rate(K, v, 90 if q.get("fast") else 180)
    if do == "improve": say(.1, "Trying what helps"); return direct.improve(K, v, q.get("when", "night"))
    if do == "advise": A = direct.advise(K, v, q.get("when")); return {**A, "ladder": [{k: r[k] for k in ("step", "title", "points", "score", "gain", "what_to_do", "why", "preset", "view", "watch_out") if k in r} for r in A["ladder"]]}
    raise ValueError(f"I cannot {do!r}")


def main():
    out = os.fdopen(os.dup(1), "w"); os.dup2(2, 1); J = None      # whatever a library prints must not get between the answers
    def put(**k): out.write(json.dumps(k, default=float) + "\n"); out.flush()
    for line in sys.stdin:
        q = json.loads(line); n = q["n"]; J = q.get("room", J)
        try: put(n=n, answer=answer(q, J, lambda part, text: put(n=n, part=part, say=text)))
        except (ValueError, KeyError) as e: put(n=n, error=str(e.args[0] if e.args else e))
        except Exception as e: traceback.print_exc(); put(n=n, error=f"{type(e).__name__}: {e}")


if __name__ == "__main__": main()
