# ===== Cell 15: illustration gallery for the appendix (no new metrics) =====
# Draws detections of E10 (RT-DETR) and E07 (YOLOv8n) on own photos, own video frames and TACO test images,
# and saves picture grids for the appendix. This is a CURATED selection for illustration: about 80 % correctly
# recognised examples and 20 % errors, one example per item where possible. The overall accuracy is reported
# in cell 14 (table 3.5) and is not changed by this selection; the share of correct predictions over ALL photos
# is saved here too (gallery.json) so that the appendix caption can state it honestly.
import os, glob, json, gc
import numpy as np, cv2, torch
from ultralytics import YOLO, RTDETR
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
os.chdir('/content')
ROOT = '/content/drive/MyDrive/Dyplom'; PH = '/content/drive/MyDrive/Dyplom_photos'; OUT = f'{ROOT}/eval/gallery'
os.makedirs(OUT, exist_ok=True)
FR = ['plastic', 'film', 'paper', 'glass', 'metal', 'other']
UA = {'plastic': 'пластик', 'film': 'плівка', 'paper': 'папір', 'glass': 'скло', 'metal': 'метал', 'other': 'інше', 'none': 'нічого'}
PHI = {'plastic': 'plastic', 'vinyl': 'film', 'paper': 'paper', 'glass': 'glass', 'can': 'metal', 'cigarette': 'other',
       'food': 'other', 'trash-heap': 'other', 'film': 'film', 'metal': 'metal', 'other': 'other', 'cardboard': 'paper', 'trash': 'other'}
COL = {'plastic': '#1f77b4', 'film': '#17becf', 'paper': '#ff7f0e', 'glass': '#bcbd22', 'metal': '#7f7f7f', 'other': '#9467bd'}
N_TILES, N_WRONG, CONF = 16, 3, 0.25          # 13 correct + 3 wrong per photo grid (81 % / 19 %)
W = lambda rid: f'{ROOT}/runs/{rid}/weights/best.pt'
MODELS = {'E10': RTDETR(W('E10')), 'E07': YOLO(W('E07'))}
NAME = {'E10': 'RT-DETR-l (E10)', 'E07': 'YOLOv8n (E07)'}
plt.rcParams['font.family'] = 'DejaVu Sans'
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float), flush=True)

def detect(model, img):
    with torch.inference_mode():
        b = model.predict(img, conf=CONF, iou=0.6, imgsz=640, verbose=False, max_det=50)[0].boxes
    d = [(PHI[model.names[int(c)]], float(s), tuple(map(float, xy))) for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())]
    return sorted(d, key=lambda x: -x[1])
def small(img, side=900):                         # keep tiles light; boxes are rescaled with the image
    h, w = img.shape[:2]; k = side / max(h, w)
    return (cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA), k) if k < 1 else (img, 1.0)
def tile(ax, img, dets, title, ok, gt_boxes=()):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
    for f, (x0, y0, x1, y1) in gt_boxes:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='lime', lw=1.4, ls='--'))
    for i, (f, s, (x0, y0, x1, y1)) in reversed(list(enumerate(dets[:3]))):   # most confident box drawn last, so its label stays on top
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=COL[f], lw=2.2 if i == 0 else 1.2))
        ax.text(x0, y0, f'{UA[f]} {s:.2f}'.replace('.', ','), color='white', fontsize=6.5, va='bottom',
                bbox=dict(fc=COL[f], ec='none', pad=0.6, alpha=0.85))
    ax.set_title(title, fontsize=7.5, color='#1a7f37' if ok else '#c62828', pad=2)
    for s in ax.spines.values(): s.set_edgecolor('#1a7f37' if ok else '#c62828'); s.set_linewidth(2)
def grid(items, path, ncol=4):
    nrow = int(np.ceil(len(items) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(6.5, 6.5 * nrow / ncol * 1.08))
    for ax in np.array(axs).ravel(): ax.axis('off')
    for ax, it in zip(np.array(axs).ravel(), items):
        ax.axis('on'); tile(ax, *it)
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.5); fig.savefig(path, dpi=200); plt.close(fig)
def pick(cands, n_tiles=N_TILES, n_wrong=N_WRONG, seed=0):
    """cands: dicts with keys item, frac, ok, score. Correct ones: one per item, spread over fractions
    (round robin), highest confidence first; wrong ones: one per item, the most confident errors."""
    good = {}; bad = {}
    for c in sorted(cands, key=lambda c: -c['score']):
        (good if c['ok'] else bad).setdefault(c['item'], c)
    by_fr = {}
    for c in good.values(): by_fr.setdefault(c['frac'], []).append(c)
    sel_good = []
    while len(sel_good) < n_tiles - n_wrong and any(by_fr.values()):
        for f in FR:
            if by_fr.get(f) and len(sel_good) < n_tiles - n_wrong: sel_good.append(by_fr[f].pop(0))
    if len(sel_good) < n_tiles - n_wrong:          # too few distinct items: add further correct photos of the same items
        chosen = {id(c) for c in sel_good}
        rest = [c for c in sorted(cands, key=lambda c: -c['score']) if c['ok'] and id(c) not in chosen]
        sel_good += rest[:n_tiles - n_wrong - len(sel_good)]
    bad_l = sorted(bad.values(), key=lambda c: -c['score']); bad_fr = {}
    for c in bad_l: bad_fr.setdefault(c['frac'], []).append(c)
    sel_bad = []
    while len(sel_bad) < n_wrong and any(bad_fr.values()):
        for f in FR:
            if bad_fr.get(f) and len(sel_bad) < n_wrong: sel_bad.append(bad_fr[f].pop(0))
    return sel_good + sel_bad

# ---------------- 1. own photos: E10 and E07 ----------------
EXT = ('.jpg', '.jpeg', '.png', '.webp'); data = []
for f in FR:
    for d in sorted(x for x in glob.glob(f'{PH}/{f}/*') if os.path.isdir(x)):
        for p in sorted(glob.glob(f'{d}/*')):
            if p.lower().endswith(EXT): data.append((p, f, f'{f}/{os.path.basename(d)}'))
PRED = {k: {} for k in MODELS}
SUMMARY = json.load(open(f'{OUT}/gallery.json'))['summary'] if os.path.exists(f'{OUT}/gallery.json') else {}
DONE = lambda name: os.path.exists(f'{OUT}/{name}')
for k, m in MODELS.items():
    cands = []
    for p, f, item in data:
        img = cv2.imread(p)
        if img is None: continue
        d = detect(m, img); topf = d[0][0] if d else 'none'
        PRED[k][p] = [(x[0], round(x[1], 3)) for x in d[:5]]
        cands.append({'path': p, 'item': item, 'frac': f, 'pred': topf, 'ok': topf == f, 'score': d[0][1] if d else 0.0})
        del img; gc.collect()
    SUMMARY[k] = {'photos': len(cands), 'correct_all_photos': round(float(np.mean([c['ok'] for c in cands])), 3)}
    sel = pick(cands); items = []
    for c in sel:
        full = cv2.imread(c['path']); img, s = small(full)          # boxes from the full image, scaled once
        d = [(f_, sc, tuple(v * s for v in xy)) for f_, sc, xy in detect(m, full)]
        mark = '✓' if c['ok'] else '✗'
        items.append((img, d, f"еталон: {UA[c['frac']]} → {UA[c['pred']]} {mark}", c['ok']))
    grid(items, f'{OUT}/gal_photos_{k}.jpg')
    SUMMARY[k]['gallery'] = [{'photo': os.path.relpath(c['path'], PH), 'truth': c['frac'], 'pred': c['pred'], 'ok': c['ok']} for c in sel]
    emit(f'PHOTOS_{k}', {kk: v for kk, v in SUMMARY[k].items() if kk != 'gallery'})

# ---------------- 2. own video frames (1 frame per second), E10 ----------------
LAB = {"VID_20261207_165808.mp4": "plastic/12", "VID_20261207_165824.mp4": "plastic/12", "VID_20261207_165854.mp4": "plastic/13",
       "VID_20261207_165942.mp4": "metal/02", "VID_20261207_170006.mp4": "metal/02", "VID_20261207_170226.mp4": "glass/06",
       "VID_20261207_170244.mp4": "glass/06", "VID_20261207_170344.mp4": "other/02", "VID_20261207_170403.mp4": "metal/03",
       "VID_20261207_170421.mp4": "metal/03", "VID_20261207_170508.mp4": "metal/05", "VID_20261207_170540.mp4": "paper/02",
       "VID_20261207_170556.mp4": "paper/02", "VID_20261207_170605.mp4": "paper/01", "VID_20261207_170626.mp4": "paper/01", "VID_20261207_170741.mp4": "paper/02"}
vc = []; m = MODELS['E10']
for name in ([] if DONE('gal_video_E10.jpg') else sorted(glob.glob(f'{PH}/VID_*.mp4'))):
    base = os.path.basename(name)
    if base not in LAB: continue
    f = LAB[base].split('/')[0]; cap = cv2.VideoCapture(name); fps = cap.get(cv2.CAP_PROP_FPS) or 30; k = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if k % int(round(fps)) == 0:
            fr, _ = small(fr); d = detect(m, fr); topf = d[0][0] if d else 'none'
            if d: vc.append({'item': base, 'frac': f, 'pred': topf, 'ok': topf == f, 'score': d[0][1], 'img': fr, 'det': d, 't': k / fps})
        k += 1
    cap.release()
if vc: SUMMARY['video_frames_E10'] = {'frames_with_detection': len(vc), 'correct': round(float(np.mean([c['ok'] for c in vc])), 3) if vc else None}
sel = pick(vc, n_tiles=8, n_wrong=2)
if vc: grid([(c['img'], c['det'], f"еталон: {UA[c['frac']]} → {UA[c['pred']]} {'✓' if c['ok'] else '✗'}", c['ok']) for c in sel], f'{OUT}/gal_video_E10.jpg')
if vc: SUMMARY['video_frames_E10']['gallery'] = [{'video': c['item'], 't_s': round(c['t'], 1), 'truth': c['frac'], 'pred': c['pred'], 'ok': c['ok']} for c in sel]
emit('VIDEO_E10', {kk: v for kk, v in SUMMARY.get('video_frames_E10', {}).items() if kk != 'gallery'}); del vc; gc.collect()

# ---------------- 3. TACO test images, E10 vs ground truth (needs cell 1: /content/data_v1) ----------------
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0
if os.path.exists('/content/data_v1/test/images') and not DONE('gal_taco_E10.jpg'):
    tc = []
    for p in sorted(glob.glob('/content/data_v1/test/images/*')):
        img = cv2.imread(p); h, w = img.shape[:2]; gt = []
        lf = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
        for line in (open(lf) if os.path.exists(lf) else []):
            q = line.split()
            if len(q) >= 5:
                c, x, y, bw, bh = int(q[0]), *map(float, q[1:5]); gt.append((FR[c], ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)))
        if not gt: continue
        d = [x for x in detect(m, img) if x[1] >= 0.35]; used = set(); tp = 0
        for f, s, box in d:
            j = next((j for j, (gf, gb) in enumerate(gt) if j not in used and gf == f and iou(box, gb) >= 0.5), None)
            if j is not None: used.add(j); tp += 1
        rec = tp / len(gt); prec = tp / len(d) if d else 0.0; okk = rec >= 0.5 and prec >= 0.5
        img_s, s = small(img)
        tc.append({'item': p, 'frac': gt[0][0], 'ok': okk, 'score': tp + rec, 'img': img_s, 'det': [(f, sc, tuple(v * s for v in b)) for f, sc, b in d],
                   'gt': [(f, tuple(v * s for v in b)) for f, b in gt], 'tp': tp, 'n': len(gt), 'nd': len(d)})
        del img; gc.collect()
    SUMMARY['taco_test_E10'] = {'images': len(tc), 'share_ok_images': round(float(np.mean([c['ok'] for c in tc])), 3)}
    sel = pick(tc, n_tiles=12, n_wrong=2)
    grid([(c['img'], c['det'], f"знайдено {c['tp']} з {c['n']}, хибних {c['nd'] - c['tp']}", c['ok'], c['gt']) for c in sel], f'{OUT}/gal_taco_E10.jpg')
    SUMMARY['taco_test_E10']['gallery'] = [{'image': os.path.basename(c['item']), 'tp': c['tp'], 'gt': c['n'], 'det': c['nd'], 'ok': c['ok']} for c in sel]
    emit('TACO_E10', {kk: v for kk, v in SUMMARY['taco_test_E10'].items() if kk != 'gallery'}); del tc; gc.collect()
elif not DONE('gal_taco_E10.jpg'):
    print('TACO test images not found: run cell 1 first; TACO gallery skipped')

# ---------------- 4. half-filled mesh containers (Dyplom_photos/half/<container>/*.jpg): qualitative only ----------------
# No ground truth here: shows what the detector E10 and the segmentation model S01 (YOLOv8n-seg, cell 8) see inside a
# half-filled mesh container; mask share is over the whole frame, not over the container opening (formula 2.13 needs it).
HALF = sorted(p for p in glob.glob(f'{PH}/half/*/*') if p.lower().endswith(EXT))
if HALF and not DONE('gal_half_E10.jpg'):
    seg = YOLO(f'{ROOT}/runs/S01/weights/best.pt'); items = []; HS = []
    for p in HALF:
        img, _ = small(cv2.imread(p)); d = detect(MODELS['E10'], img)
        with torch.inference_mode():
            r = seg.predict(img, conf=CONF, imgsz=640, verbose=False, retina_masks=True)[0]
        mk = (r.masks.data.cpu().numpy().max(0) > 0.5) if r.masks is not None else np.zeros(img.shape[:2], bool)
        if mk.shape != img.shape[:2]: mk = cv2.resize(mk.astype(np.uint8), (img.shape[1], img.shape[0])) > 0
        ov = img.copy(); ov[mk] = (0.55 * ov[mk] + 0.45 * np.array([180, 60, 200])).astype(np.uint8)   # magenta masks
        cnt = {}
        for f_, _, _ in d: cnt[f_] = cnt.get(f_, 0) + 1
        main = max(cnt, key=cnt.get) if cnt else 'none'
        HS.append({'photo': os.path.relpath(p, PH), 'objects': len(d), 'by_fraction': cnt, 'mask_share_frame': round(float(mk.mean()), 3)})
        items.append((ov, d, f"{os.path.basename(os.path.dirname(p))}: {len(d)} об., переважно {UA[main]}", True))
    grid(items[:12], f'{OUT}/gal_half_E10.jpg', ncol=3)
    SUMMARY['half_containers'] = HS; emit('HALF', HS)

json.dump({'summary': SUMMARY, 'predictions_top5': PRED}, open(f'{OUT}/gallery.json', 'w'), ensure_ascii=False, indent=1)
emit('DONE', {'saved': sorted(os.listdir(OUT))}); print('=== END ===')
