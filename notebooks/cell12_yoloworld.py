# ===== Cell 12: Study 4 (pre-registered 7.12.2026 22:30) — zero-shot YOLO-World vs trained E07 =====
# Question: can an open-vocabulary detector find the 6 fractions WITHOUT any training on our data?
# Plan fixed before looking at the test split:
#   * models: yolov8s-worldv2 (size comparable to E07 on CPU) and yolov8l-worldv2 (best case for zero-shot);
#   * prompt sets: A = one generic word per fraction, B = several object descriptions per fraction (fixed below);
#   * model x prompt set chosen on the TACO VALIDATION split only; the TACO test split is used ONCE;
#   * metric and evaluator identical to cell 3 (mAP50, 101-point AP, COCO-style matching, IoU 0.5);
#   * primary comparison: paired bootstrap (B = 1000) of test mAP50, zero-shot minus E07;
#   * CPU latency per frame (batch 1, 640 px, PyTorch) for E07 and the chosen zero-shot model.
import os, glob, json, time
import numpy as np, cv2, torch, torchvision
from ultralytics import YOLO, YOLOWorld
os.chdir('/content')
ROOT = '/content/drive/MyDrive/Dyplom'; OUT = f'{ROOT}/eval/study4_world'; os.makedirs(OUT, exist_ok=True)
FR = ['plastic', 'film', 'paper', 'glass', 'metal', 'other']
PHI = {'plastic': 'plastic', 'vinyl': 'film', 'paper': 'paper', 'glass': 'glass', 'can': 'metal', 'cigarette': 'other',
       'food': 'other', 'trash-heap': 'other', 'film': 'film', 'metal': 'metal', 'other': 'other', 'cardboard': 'paper', 'trash': 'other'}
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float))
assert os.path.isdir('/content/data_v1/test/images'), 'спершу запустіть клітинку 1 (дані data_v1)'

PROMPTS = {
    'A': {'plastic': ['plastic'], 'film': ['plastic film'], 'paper': ['paper'], 'glass': ['glass'],
          'metal': ['metal'], 'other': ['trash']},
    'B': {'plastic': ['plastic bottle', 'plastic cup', 'plastic container', 'plastic lid', 'plastic straw'],
          'film': ['plastic bag', 'plastic wrapper', 'plastic film'],
          'paper': ['paper', 'cardboard box', 'paper cup', 'carton'],
          'glass': ['glass bottle', 'glass jar', 'broken glass'],
          'metal': ['metal can', 'aluminium can', 'bottle cap', 'metal lid'],
          'other': ['cigarette butt', 'food waste', 'trash']},
}
MODELS = ['yolov8s-worldv2.pt', 'yolov8l-worldv2.pt']

# ---------- evaluator (identical to cell 3) ----------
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
            best, bj = thr, -1
            for j, gb in enumerate(g):
                if not used[j]:
                    v = iou(box, gb)
                    if v >= best: best, bj = v, j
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
        for k, m in enumerate(ms): vals[b, k] = m.metrics(idx)['mAP50']
    return vals

# ---------- predictions ----------
import gc, psutil
def ram(): return f"RAM {psutil.Process().memory_info().rss / 2**30:.1f} ГБ"
def predict_trained(rid, imgs):
    m = YOLO(f'{ROOT}/runs/{rid}/weights/best.pt'); out = []
    for i, p in enumerate(imgs):                    # one image at a time: bounded memory
        with torch.inference_mode():
            b = m.predict(p, conf=0.001, iou=0.6, imgsz=640, verbose=False, max_det=300)[0].boxes
        out.append([(FR.index(PHI[m.names[int(c)]]), float(s), tuple(map(float, xy)))
                    for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())])
    del m; gc.collect(); torch.cuda.empty_cache(); return out
def predict_world(weights, pset, imgs):
    m = YOLOWorld(weights); texts, frac = [], []
    for f in FR:
        for t in PROMPTS[pset][f]: texts.append(t); frac.append(FR.index(f))
    m.set_classes(texts); out = []
    print(f'  {weights} | {pset}: класів {len(texts)}, {ram()}', flush=True)
    for i, p in enumerate(imgs):
        with torch.inference_mode():
            b = m.predict(p, conf=0.001, iou=0.6, imgsz=640, verbose=False, max_det=300)[0].boxes
        cls = torch.tensor([frac[int(c)] for c in b.cls.tolist()], dtype=torch.long)
        xy, sc = b.xyxy.cpu(), b.conf.cpu(); keep = []
        for c in range(len(FR)):                       # several prompts -> one fraction: NMS inside each fraction
            ii = torch.where(cls == c)[0]
            if len(ii): keep += ii[torchvision.ops.nms(xy[ii], sc[ii], 0.6)].tolist()
        keep = sorted(keep, key=lambda i: -float(sc[i]))[:300]
        out.append([(int(cls[i]), float(sc[i]), tuple(map(float, xy[i].tolist()))) for i in keep])
        if i % 50 == 0: print(f'    {i}/{len(imgs)} {ram()}', flush=True)
    del m; gc.collect(); torch.cuda.empty_cache(); return out

VAL_IMGS, VAL_GT = load_split('valid'); TEST_IMGS, TEST_GT = load_split('test')
print('валідація:', len(VAL_IMGS), 'тест:', len(TEST_IMGS), ram(), flush=True)
VAL = {}
for w in MODELS:
    for ps in PROMPTS:
        t0 = time.time(); mt = Matched(predict_world(w, ps, VAL_IMGS), VAL_GT).metrics()
        VAL[f'{w[:-3]}|{ps}'] = {'val_mAP50': round(mt['mAP50'], 4), 'P': round(mt['P'], 3), 'R': round(mt['R'], 3),
                                 'AP50': {k: round(v, 3) for k, v in mt['AP50'].items()}, 'min': round((time.time() - t0) / 60, 1)}
        emit('VAL', {f'{w[:-3]}|{ps}': VAL[f'{w[:-3]}|{ps}']})
CHOSEN = max(VAL, key=lambda k: VAL[k]['val_mAP50']); cw, cps = CHOSEN.split('|'); cw += '.pt'
emit('CHOSEN_ON_VAL', {'chosen': CHOSEN})

# ---------- single evaluation on the test split ----------
M_W = Matched(predict_world(cw, cps, TEST_IMGS), TEST_GT); M_E = Matched(predict_trained('E07', TEST_IMGS), TEST_GT)
mw, me = M_W.metrics(), M_E.metrics()
BV = bootstrap([M_E, M_W]); d = BV[:, 1] - BV[:, 0]
# same-size model as a reference too, in case the large one was chosen
REF_S = None
if not cw.startswith('yolov8s'):
    ms_ = Matched(predict_world('yolov8s-worldv2.pt', cps, TEST_IMGS), TEST_GT).metrics(); REF_S = round(ms_['mAP50'], 4)

# ---------- CPU latency (batch 1, 640 px, PyTorch), as in table 3.11 ----------
def cpu_ms(model, n=30):
    ims = TEST_IMGS[:n]
    model.predict(ims[0], imgsz=640, device='cpu', verbose=False)
    t = []
    for p in ims:
        t0 = time.perf_counter(); model.predict(p, imgsz=640, device='cpu', verbose=False); t.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(t)), 1)
wm = YOLOWorld(cw); wm.set_classes([t for f in FR for t in PROMPTS[cps][f]])
LAT = {'E07': cpu_ms(YOLO(f'{ROOT}/runs/E07/weights/best.pt')), cw[:-3]: cpu_ms(wm),
       'params_M': {'E07': round(sum(p.numel() for p in YOLO(f'{ROOT}/runs/E07/weights/best.pt').model.parameters()) / 1e6, 2),
                    cw[:-3]: round(sum(p.numel() for p in wm.model.parameters()) / 1e6, 2)}}

RES = {'val': VAL, 'chosen': CHOSEN, 'n_test': len(TEST_IMGS),
       'test_world': {'mAP50': round(mw['mAP50'], 4), 'ci95': [round(float(np.percentile(BV[:, 1], q)), 4) for q in (2.5, 97.5)],
                      'P': round(mw['P'], 3), 'R': round(mw['R'], 3), 'AP50': {k: round(v, 3) for k, v in mw['AP50'].items()}},
       'test_E07': {'mAP50': round(me['mAP50'], 4), 'ci95': [round(float(np.percentile(BV[:, 0], q)), 4) for q in (2.5, 97.5)],
                    'AP50': {k: round(v, 3) for k, v in me['AP50'].items()}},
       'diff_world_minus_E07': round(float(mw['mAP50'] - me['mAP50']), 4),
       'diff_ci95': [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)],
       'test_world_s_same_prompts': REF_S, 'cpu_ms_median': LAT, 'cpu': os.popen('lscpu | grep "Model name"').read().strip()}
json.dump(RES, open(f'{OUT}/study4_world.json', 'w'), ensure_ascii=False, indent=1)
emit('STUDY4', RES); print('=== END ===')
