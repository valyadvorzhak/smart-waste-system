# ===== Cell 13: Study 5 / ladder step E10 (pre-registered 8.12.2026 00:50) — transformer detector RT-DETR =====
# Question: does a transformer detector (RT-DETR-l) beat the lightweight YOLO on the same data, and at what CPU cost?
# Plan fixed before training:
#   * E10 = RT-DETR-l (COCO-pretrained, Ultralytics), trained on data v1 (TACO, 6 fractions) exactly like E03/E04:
#     100 epochs max, patience 20, 640 px, seed 0; checkpoints on Drive so a disconnect only costs time;
#   * model selection is not needed (one run); evaluation once on the TACO test split with the cell 3 evaluator;
#   * primary comparison: paired bootstrap (B = 1000) of test mAP50, E10 minus E03 (same data, same budget);
#     E07 (selected model) reported as a reference in the same run;
#   * CPU latency per frame (batch 1, 640 px, PyTorch, median of 30 test images) for E03, E07 and E10.
import os, glob, json, time
import numpy as np, cv2, torch
from ultralytics import YOLO, RTDETR
os.chdir('/content')
ROOT = '/content/drive/MyDrive/Dyplom'; OUT = f'{ROOT}/eval/study5_rtdetr'; os.makedirs(OUT, exist_ok=True)
FR = ['plastic', 'film', 'paper', 'glass', 'metal', 'other']
PHI = {'plastic': 'plastic', 'vinyl': 'film', 'paper': 'paper', 'glass': 'glass', 'can': 'metal', 'cigarette': 'other',
       'food': 'other', 'trash-heap': 'other', 'film': 'film', 'metal': 'metal', 'other': 'other', 'cardboard': 'paper', 'trash': 'other'}
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float), flush=True)
assert os.path.exists('/content/data_v1/data.yaml'), 'спершу запустіть клітинку 1 (дані data_v1)'

# ---------- 1. training with resume ----------
RID = 'E10'; last = f'{ROOT}/runs/{RID}/weights/last.pt'; best = f'{ROOT}/runs/{RID}/weights/best.pt'
t0 = time.time()
if os.path.exists(best) and not os.path.exists(last):
    pass                                             # finished earlier
elif os.path.exists(last):
    try: RTDETR(last).train(resume=True)
    except AssertionError as e: print('resume skipped:', e)
else:
    RTDETR('rtdetr-l.pt').train(data='/content/data_v1/data.yaml', epochs=100, patience=20, imgsz=640, batch=8, seed=0,
                                deterministic=False, project=f'{ROOT}/runs', name=RID, exist_ok=True, verbose=False,
                                plots=True, save_period=5, workers=2)
train_min = round((time.time() - t0) / 60, 1)
m10 = RTDETR(best)
v = m10.val(data='/content/data_v1/data.yaml', split='val', imgsz=640, batch=8, verbose=False, plots=False,
            project=f'{ROOT}/runs', name=RID + '_val', exist_ok=True)
VAL = {'P': round(float(v.box.mp), 4), 'R': round(float(v.box.mr), 4), 'mAP50': round(float(v.box.map50), 4),
       'mAP50_95': round(float(v.box.map), 4), 'params_M': round(sum(p.numel() for p in m10.model.parameters()) / 1e6, 2),
       'train_min_this_session': train_min}
emit('E10_VAL', VAL)

# ---------- 2. evaluator (identical to cell 3) ----------
def load_split(split):
    imgs = sorted(glob.glob(f'/content/data_v1/{split}/images/*')); gts = []
    for p in imgs:
        h, w = cv2.imread(p).shape[:2]; g = []
        lf = f'/content/data_v1/{split}/labels/' + os.path.splitext(os.path.basename(p))[0] + '.txt'
        if os.path.exists(lf):
            for line in open(lf):
                q = line.split()
                if len(q) >= 5:
                    c, x, y, bw, bh = int(q[0]), *map(float, q[1:5])
                    g.append((c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
        gts.append(g)
    return imgs, gts
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0
def match_image(preds, gts, thr=0.5):
    res, ngt = [], np.zeros(len(FR), int)
    for c in range(len(FR)):
        g = [x[1:] for x in gts if x[0] == c]; ngt[c] = len(g); used = [False] * len(g)
        for s, box in sorted([(p[1], p[2]) for p in preds if p[0] == c], reverse=True):
            best_, bj = thr, -1
            for j, gb in enumerate(g):
                if not used[j]:
                    vv = iou(box, gb)
                    if vv >= best_: best_, bj = vv, j
            if bj >= 0: used[bj] = True
            res.append((c, s, 1 if bj >= 0 else 0))
    return res, ngt
def ap101(conf, tp, ngt):
    if ngt == 0: return np.nan
    if len(conf) == 0: return 0.0
    o = np.argsort(-conf); tp = tp[o]; ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / ngt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101); return float(np.trapezoid(np.interp(x, mrec, mpre), x))
class Matched:
    def __init__(self, preds, gts): self.per = [match_image(p, g) for p, g in zip(preds, gts)]
    def metrics(self, idx=None, op=0.25):
        idx = range(len(self.per)) if idx is None else idx
        cl, cf, tp, ngt = [], [], [], np.zeros(len(FR), int)
        for i in idx:
            r, n = self.per[i]; ngt += n
            for c, s, t in r: cl.append(c); cf.append(s); tp.append(t)
        cl, cf, tp = np.array(cl, int), np.array(cf), np.array(tp)
        aps = [ap101(cf[cl == c], tp[cl == c], ngt[c]) for c in range(len(FR))]
        sel = cf >= op; P = tp[sel].sum() / max(sel.sum(), 1); R = tp[sel].sum() / max(ngt.sum(), 1)
        return {'mAP50': float(np.nanmean(aps)), 'P': float(P), 'R': float(R), 'AP50': dict(zip(FR, aps))}
def bootstrap(ms, B=1000, seed=0):
    rng = np.random.default_rng(seed); n = len(ms[0].per); vals = np.zeros((B, len(ms)))
    for b in range(B):
        idx = rng.integers(0, n, n)
        for k, mm in enumerate(ms): vals[b, k] = mm.metrics(idx)['mAP50']
    return vals
def predict(model, imgs):
    out = []
    for p in imgs:                                     # one image at a time: bounded memory
        with torch.inference_mode():
            b = model.predict(p, conf=0.001, iou=0.6, imgsz=640, verbose=False, max_det=300)[0].boxes
        out.append([(FR.index(PHI[model.names[int(c)]]), float(s), tuple(map(float, xy)))
                    for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())])
    return out

# ---------- 3. single evaluation on the test split ----------
TEST_IMGS, TEST_GT = load_split('test')
MODELS = {'E03': YOLO(f'{ROOT}/runs/E03/weights/best.pt'), 'E07': YOLO(f'{ROOT}/runs/E07/weights/best.pt'), 'E10': m10}
M = {k: Matched(predict(mm, TEST_IMGS), TEST_GT) for k, mm in MODELS.items()}
BV = bootstrap([M['E03'], M['E07'], M['E10']])
ci = lambda a: [round(float(np.percentile(a, q)), 4) for q in (2.5, 97.5)]
TEST = {k: {'mAP50': round(M[k].metrics()['mAP50'], 4), 'ci95': ci(BV[:, i]), 'P': round(M[k].metrics()['P'], 3),
            'R': round(M[k].metrics()['R'], 3), 'AP50': {c: round(x, 3) for c, x in M[k].metrics()['AP50'].items()}}
        for i, k in enumerate(['E03', 'E07', 'E10'])}
d03 = BV[:, 2] - BV[:, 0]; d07 = BV[:, 2] - BV[:, 1]

# ---------- 4. CPU latency (batch 1, 640 px, PyTorch), as in study 4 ----------
def cpu_ms(model, n=30):
    ims = TEST_IMGS[:n]; model.predict(ims[0], imgsz=640, device='cpu', verbose=False); t = []
    for p in ims:
        t0 = time.perf_counter(); model.predict(p, imgsz=640, device='cpu', verbose=False); t.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(t)), 1)
LAT = {k: cpu_ms(mm) for k, mm in MODELS.items()}

RES = {'E10_val': VAL, 'n_test': len(TEST_IMGS), 'test': TEST,
       'diff_E10_minus_E03': round(TEST['E10']['mAP50'] - TEST['E03']['mAP50'], 4), 'diff_E10_minus_E03_ci95': ci(d03),
       'diff_E10_minus_E07': round(TEST['E10']['mAP50'] - TEST['E07']['mAP50'], 4), 'diff_E10_minus_E07_ci95': ci(d07),
       'cpu_ms_median': LAT, 'params_M': {k: round(sum(p.numel() for p in mm.model.parameters()) / 1e6, 2) for k, mm in MODELS.items()},
       'cpu': os.popen('lscpu | grep "Model name"').read().strip()}
json.dump(RES, open(f'{OUT}/study5_rtdetr.json', 'w'), ensure_ascii=False, indent=1)
emit('STUDY5', RES); print('=== END ===')
