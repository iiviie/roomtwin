"""python3 tests/blend/check_glb.py room.glb: what survived? Reads the GLB JSON chunk (no libraries)."""
import json, struct, sys, math
b = open(sys.argv[1], "rb").read(); n = struct.unpack("<I", b[12:16])[0]; J = json.loads(b[20:20 + n]); print("GLB", len(b) / 1e6, "MB; nodes", len(J["nodes"]), "meshes", len(J["meshes"]), "materials", len(J["materials"]), "images", len(J.get("images", [])), "ext", J.get("extensionsUsed"))
for l in J.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", []): print("  light", l["name"], l["type"], "cd", round(l["intensity"], 1), "rgb", [round(x, 2) for x in l.get("color", [1, 1, 1])], {k: round(v, 2) for k, v in l.get("spot", {}).items()})
for c in J.get("cameras", []): p = c["perspective"]; print("  camera", c["name"], "yfov", round(math.degrees(p["yfov"]), 1), "aspect", round(p["aspectRatio"], 3))
for x in J["nodes"]:
    if "camera" in x or x["name"] in ("Subject", "Desk", "Ring light"): print("  node", x["name"], "t", [round(v, 3) for v in x.get("translation", [])], "children", len(x.get("children", [])), "extras", list(x.get("extras", {}))[:6])
t = sum(1 for m in J["materials"] if "baseColorTexture" in m.get("pbrMetallicRoughness", {})); print("  materials with a colour texture", t, "| KHR_texture_transform", any("extensions" in m.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}) for m in J["materials"]))
