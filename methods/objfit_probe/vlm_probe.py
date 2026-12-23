"""Ask the claude CLI for named keypoints in one photo. usage: probe.py IMG_7280 [model] [tag]"""
import json, subprocess, sys, time
from PIL import Image
name = sys.argv[1]; model = sys.argv[2] if len(sys.argv) > 2 else 'opus'; tag = sys.argv[3] if len(sys.argv) > 3 else model
W, H = Image.open(f'vlm/img/{name}.jpg').size
SPEC = {
 'wardrobe': 'tall black cupboard; box corners of the CARCASS: top_front_left top_front_right top_back_left top_back_right bottom_front_left bottom_front_right bottom_back_left bottom_back_right; mirror_tl mirror_tr mirror_bl mirror_br (mirror glass corners)',
 'desk': 'the big wooden desk with drawer pedestal (not the small folding side table next to it); corners of the table-top UPPER surface: top_front_left top_front_right top_back_left top_back_right; pedestal_bottom_front_right (floor-level front right corner of the drawer pedestal), pedestal_bottom_front_left',
 'monitor': 'screen panel outer corners: tl tr bl br',
 'purifier': 'white air purifier body: top_front_left top_front_right top_back_left top_back_right bottom_front_left bottom_front_right (front = wide perforated face)',
 'suitcase': 'teal suitcase lying flat, outer box: top_a top_b top_c top_d (4 corners of the upper face, clockwise seen from above, a = the corner nearest the camera), bottom_a (floor-level point under a)',
 'floor_table': 'small folding laptop table with striped top: corners of the top a b c d (clockwise seen from above, a = nearest the camera)',
 'mattress': 'checked floor mattress, top outline corners a b c d (clockwise seen from above, a = nearest the camera)',
 'ring_light': 'ring_center, ring_top, ring_bottom, ring_left, ring_right (extreme points of the ring outer edge), pole_top (just under the ring), hub (tripod leg joint), foot_1 foot_2 foot_3 (leg tips, left to right in the image)',
 'chair': 'plastic armchair: seat_front_left seat_front_right back_top_left back_top_right arm_front_left arm_front_right leg_front_left_foot leg_front_right_foot leg_back_left_foot leg_back_right_foot (left/right for a person SITTING in it)',
 'ceiling_fan': 'hub_center (bottom of motor), blade_tip_1 blade_tip_2 blade_tip_3 (left to right in the image)',
 'tube_light': 'end_left end_right',
 'door_room': 'the open hinged door leaf: top_hinge top_free bottom_hinge bottom_free',
}
prompt = f"""Read the image file {name}.jpg in the current directory. It is {W} pixels wide and {H} pixels high (origin top-left, x right, y down).
Localise the named keypoints of these objects as precisely as you can, in pixels of that {W}x{H} image. Left/right/front are as seen by a person standing in front of the object and looking at it, unless stated otherwise.
Only give a keypoint if its true position is inside the image and you can see it (vis=1), or if it is hidden behind something but its position is well determined by straight edges you can see (vis=0.5). Skip objects and keypoints you cannot place. sigma = your honest 1-sigma error in pixels.
Objects and keypoint names:
""" + '\n'.join(f'- {k}: {v}' for k, v in SPEC.items())
schema = {"type": "object", "properties": {"objects": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string", "enum": list(SPEC)},
  "bbox": {"type": "array", "items": {"type": "number"}, "description": "x0,y0,x1,y1 of the visible part"},
  "keypoints": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}, "vis": {"type": "number"}, "sigma": {"type": "number"}}, "required": ["name", "x", "y", "vis", "sigma"]}}},
  "required": ["id", "bbox", "keypoints"]}}}, "required": ["objects"]}
t = time.time()
r = subprocess.run(['claude', '-p', prompt, '--model', model, '--tools', 'Read', '--allowedTools', 'Read', '--safe-mode', '--strict-mcp-config', '--no-session-persistence', '--output-format', 'json', '--json-schema', json.dumps(schema)],
                   cwd='vlm/img', capture_output=True, text=True, stdin=subprocess.DEVNULL)
try: d = json.loads(r.stdout)
except Exception: print(r.stdout[:2000], r.stderr[:2000]); sys.exit(1)
out = d.get('structured_output'); 
json.dump({'size': [W, H], 'model': model, 'secs': round(time.time() - t, 1), 'usage': d.get('usage'), 'cost_usd': d.get('total_cost_usd'), 'out': out, 'result': None if out else d.get('result')}, open(f'vlm/{name}.{tag}.json', 'w'), indent=1)
print(name, model, round(time.time() - t), 's', d.get('is_error'), 'nominal usd', d.get('total_cost_usd'), 'objs', [ (o['id'], len(o['keypoints'])) for o in (out or {}).get('objects', [])], (d.get('result') or '')[:200] if not out else '')
