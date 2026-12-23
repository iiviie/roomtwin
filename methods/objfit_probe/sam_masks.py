"""SAM 2.1 small masks from box prompts; IoU against fitted silhouettes; crops for MIDI."""
import os, sys, time, json, numpy as np, torch, cv2
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from transformers import Sam2Model, Sam2Processor
from PIL import Image
sys.path.insert(0, "/Users/divyansh/cursor-projects/roomtwin/.claude/worktrees/research-objects/methods/objfit_probe"); sys.argv = ["x", "--pass2"]; import fit
B = {"chair": [("7280", (508, 735, 778, 1075), [(560, 800), (610, 930), (640, 1040), (700, 835), (760, 980)], [(700, 760), (560, 980), (720, 960)]), ("7285", (470, 830, 850, 1180), [(560, 930), (700, 940), (710, 1130), (830, 1040)], [(560, 1080)])],
     "beanbag": [("7282", (45, 790, 535, 1205), [(480, 950), (150, 1010), (380, 830), (250, 1110)], [(60, 700)])],
     "wardrobe": [("7280", (58, 318, 482, 1078), [(100, 600), (400, 600), (230, 600), (300, 1000)], []), ("7281", (288, 552, 512, 948), [(310, 700), (460, 700), (380, 700)], [])],
     "monitor": [("7280", (788, 588, 1018, 755), [(900, 660)], []), ("7281", (668, 690, 785, 770), [(730, 730)], [])],
     "suitcase": [("7281", (130, 1095, 490, 1520), [(300, 1230), (300, 1400)], []), ("7283", (665, 622, 1152, 1020), [(850, 720), (900, 930)], [])]}
d = "mps"; m = Sam2Model.from_pretrained("gen/weights/sam2.1-small").to(d).eval(); p = Sam2Processor.from_pretrained("gen/weights/sam2.1-small"); res = json.load(open(fit.ROOT / "methods/objfit_probe/fit_result_pass2.json"))
os.makedirs("gen/in", exist_ok=True)
for o, L in B.items():
    for v, box, pos, neg in L:
        im = Image.open(f"vlm/img/IMG_{v}.jpg"); t = time.time()
        i = p(images=im, input_boxes=[[list(map(float, box))]], input_points=[[[list(map(float, q)) for q in pos + neg]]], input_labels=[[[1] * len(pos) + [0] * len(neg)]], return_tensors="pt").to(d)
        with torch.no_grad(): out = m(**i, multimask_output=False)
        k = p.post_process_masks(out.pred_masks.cpu(), i["original_sizes"])[0][0, 0].numpy().astype(np.uint8); s = f"{o} {v}: {time.time()-t:.1f} s, score {float(out.iou_scores.flatten()[0]):.2f}, area {k.sum()}"
        if o in res:
            r = np.zeros_like(k)
            for q in fit.MODELS[o][0](res[o]["params"])[1]: cv2.fillConvexPoly(r, fit.proj(v, np.array(q)).round().astype(np.int32), 1)
            s += f", IoU with fitted silhouette {(k & r).sum() / (k | r).sum():.3f}"
        print(s, flush=True); cv2.imwrite(f"gen/in/{o}_{v}_mask.png", k * 255)
        x0, y0, x1, y1 = box; pad = int(.12 * max(x1 - x0, y1 - y0)); a, b, c, e = max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad), min(im.height, y1 + pad)
        if o in ("chair", "beanbag"):
            f = 900 / max(c - a, e - b); sz = (round((c - a) * f), round((e - b) * f)); full = Image.open(f"vlm/img/IMG_{v}.jpg").crop((a, b, c, e)).resize(sz, Image.LANCZOS)
            full.save(f"gen/in/{o}_{v}_rgb.png"); Image.fromarray(k[b:e, a:c]).resize(sz, Image.NEAREST).save(f"gen/in/{o}_{v}_seg.png")
        if o in ("chair", "beanbag"): x = cv2.imread(f"vlm/img/IMG_{v}.jpg"); x[k == 0] = 255; cv2.imwrite(f"gen/in/{o}_{v}_cut.jpg", x[b:e, a:c])
