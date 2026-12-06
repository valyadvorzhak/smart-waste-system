# ===== Cell 3: final evaluation (TACO test split is used ONCE), bootstrap CIs, confusion matrices,
# error analysis, EigenCAM, ONNX FP32/INT8 on CPU, event-level experiment for temporal aggregation =====
!pip install -q onnx onnxruntime onnxslim
import os, glob, json, time, math, random, platform
import numpy as np, cv2, yaml, torch, mlflow
from ultralytics import YOLO
os.chdir('/content')
ROOT = '/content/drive/MyDrive/Dyplom'; OUT = f'{ROOT}/eval'; os.makedirs(OUT, exist_ok=True)
os.environ['MLFLOW_TRACKING_URI'] = 'sqlite:////content/mlflow.db'
FR = ['plastic', 'film', 'paper', 'glass', 'metal', 'other']
PHI = {'plastic': 'plastic', 'vinyl': 'film', 'paper': 'paper', 'glass': 'glass', 'can': 'metal',
       'cigarette': 'other', 'food': 'other', 'trash-heap': 'other', 'film': 'film', 'metal': 'metal', 'other': 'other',
       'cardboard': 'paper', 'trash': 'other'}
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float))

def sync_mlflow():
    os.makedirs(f'{ROOT}/mlflow', exist_ok=True)
    if os.path.exists('/content/mlflow.db'): import shutil; shutil.copy('/content/mlflow.db', f'{ROOT}/mlflow/mlflow.db')

runs = [json.loads(l) for l in open(f'{ROOT}/experiments.jsonl')]
RUN = {r['id']: r for r in runs}
cands = [r for r in runs if r['data'] != 'taco']
BEST = max(cands, key=lambda r: r['mAP50'])['id']          # model selection on VALIDATION only
emit('SELECTED', {'best_by_val': BEST, 'val_mAP50': RUN[BEST]['mAP50']})
W = lambda rid: f'{ROOT}/runs/{rid}/weights/best.pt'

# ---------- ground truth of the test split (fraction level) ----------
def load_split(split):
    imgs = sorted(glob.glob(f'/content/data_v1/{split}/images/*'))
    gts = []
    for p in imgs:
        h, w = cv2.imread(p).shape[:2]
        lf = f'/content/data_v1/{split}/labels/' + os.path.splitext(os.path.basename(p))[0] + '.txt'
        g = []
        if os.path.exists(lf):
            for line in open(lf):
                q = line.split()
                if len(q) >= 5:
                    c, x, y, bw, bh = int(q[0]), *map(float, q[1:5])
                    g.append((c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
        gts.append(g)
    return imgs, gts
TEST_IMGS, TEST_GT = load_split('test')
VAL_IMGS, VAL_GT = load_split('valid')

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0

def predict(rid, imgs, conf=0.001):
    m = YOLO(W(rid)); sz = RUN[rid]['imgsz']; out = []
    for r in m.predict(imgs, conf=conf, iou=0.6, imgsz=sz, verbose=False, stream=True, max_det=300):
        b = r.boxes
        out.append([(FR.index(PHI[m.names[int(c)]]), float(s), tuple(map(float, xy)))
                    for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())])
    return out

def match_image(preds, gts, thr=0.5):
    """COCO-style greedy matching per class; returns list of (cls, conf, tp) and n_gt per class."""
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
    def __init__(self, preds, gts):
        self.per = [match_image(p, g) for p, g in zip(preds, gts)]
        self.preds, self.gts = preds, gts
    def metrics(self, idx=None, op=0.25):
        idx = range(len(self.per)) if idx is None else idx
        cl, cf, tp, ngt = [], [], [], np.zeros(len(FR), int)
        for i in idx:
            r, n = self.per[i]; ngt += n
            for c, s, t in r: cl.append(c); cf.append(s); tp.append(t)
        cl, cf, tp = np.array(cl, int), np.array(cf), np.array(tp)
        aps = [ap101(cf[cl == c], tp[cl == c], ngt[c]) for c in range(len(FR))]
        sel = cf >= op
        P = tp[sel].sum() / max(sel.sum(), 1); R = tp[sel].sum() / max(ngt.sum(), 1)
        return {'mAP50': float(np.nanmean(aps)), 'P': float(P), 'R': float(R),
                'F1': float(2 * P * R / max(P + R, 1e-9)), 'AP50': dict(zip(FR, aps))}

def bootstrap(ms, B=1000, seed=0):
    rng = np.random.default_rng(seed); n = len(ms[0].per); vals = np.zeros((B, len(ms)))
    for b in range(B):
        idx = rng.integers(0, n, n)
        for k, m in enumerate(ms): vals[b, k] = m.metrics(idx)['mAP50']
    return vals

# ---------- 1) test-set evaluation of every run + bootstrap CIs ----------
M = {}
for r in runs:
    M[r['id']] = Matched(predict(r['id'], TEST_IMGS), TEST_GT)
order = list(M)
BV = bootstrap([M[k] for k in order])
TEST = {}
for k, rid in enumerate(order):
    met = M[rid].metrics(); lo, hi = np.percentile(BV[:, k], [2.5, 97.5])
    TEST[rid] = {**{x: round(v, 4) for x, v in met.items() if x != 'AP50'}, 'ci95': [round(lo, 4), round(hi, 4)],
                 'AP50': {c: (None if np.isnan(v) else round(v, 4)) for c, v in met['AP50'].items()}}
    emit('TEST', {'id': rid, **TEST[rid]})
b0, b1 = order.index('E01'), order.index(BEST)
d = BV[:, b1] - BV[:, b0]
PAIRED = {'best': BEST, 'baseline': 'E01', 'diff': round(float(TEST[BEST]['mAP50'] - TEST['E01']['mAP50']), 4),
          'ci95': [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
          'p_le_0': round(float((d <= 0).mean()), 4), 'criterion_+0.05_met': bool(np.percentile(d, 2.5) > 0 and d.mean() >= 0.05)}
emit('PAIRED', PAIRED)
ngt_test = np.sum([M[BEST].per[i][1] for i in range(len(TEST_IMGS))], axis=0)
emit('TEST_GT_COUNTS', dict(zip(FR, ngt_test.tolist())))
json.dump({'test': TEST, 'paired': PAIRED, 'gt_counts': dict(zip(FR, ngt_test.tolist()))}, open(f'{OUT}/test_metrics.json', 'w'), indent=1)

# ---------- 2) confusion matrices (fraction level, conf>=0.25, IoU>=0.45) ----------
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def confusion(m, conf=0.25, thr=0.45):
    K = len(FR); cm = np.zeros((K + 1, K + 1), int)   # rows: true (+background), cols: predicted (+background)
    for preds, gts in zip(m.preds, m.gts):
        P = [p for p in preds if p[1] >= conf]; usedp = [False] * len(P)
        for g in gts:
            best, bj = thr, -1
            for j, p in enumerate(P):
                if not usedp[j]:
                    v = iou(p[2], g[1:])
                    if v >= best: best, bj = v, j
            if bj >= 0: usedp[bj] = True; cm[g[0], P[bj][0]] += 1
            else: cm[g[0], K] += 1
        for j, p in enumerate(P):
            if not usedp[j]: cm[K, p[0]] += 1
    return cm
LBL = ['пластик', 'плівка', 'папір', 'скло', 'метал', 'інше', 'фон']
def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(6.2, 5.4)); n = cm.astype(float); rs = n.sum(1, keepdims=True)
    norm = np.divide(n, rs, out=np.zeros_like(n), where=rs > 0)
    ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]: ax.text(j, i, f'{cm[i,j]}\n{norm[i,j]:.2f}', ha='center', va='center', fontsize=8,
                                 color='white' if norm[i, j] > .55 else 'black')
    ax.set_xticks(range(len(LBL))); ax.set_xticklabels(LBL, rotation=45, ha='right'); ax.set_yticks(range(len(LBL))); ax.set_yticklabels(LBL)
    ax.set_xlabel('Прогноз'); ax.set_ylabel('Істинний клас'); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
CMS = {}
for rid in ['E01', BEST]:
    cm = confusion(M[rid]); CMS[rid] = cm.tolist()
    plot_cm(cm, f'{rid}: тестова вибірка, conf ≥ 0,25', f'{OUT}/cm_{rid}.png')
emit('CM', CMS); json.dump(CMS, open(f'{OUT}/confusion.json', 'w'))

# ---------- 3) error analysis: images with most errors for the selected model ----------
def draw(p, preds, gts, conf=0.25):
    im = cv2.imread(p)
    for g in gts: cv2.rectangle(im, tuple(map(int, g[1:3])), tuple(map(int, g[3:5])), (0, 200, 0), 3); cv2.putText(im, FR[g[0]], (int(g[1]), int(g[2]) + 22), 0, .8, (0, 200, 0), 2)
    for c, s, b in preds:
        if s >= conf: cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 0, 255), 2); cv2.putText(im, f'{FR[c]} {s:.2f}', (int(b[0]), max(20, int(b[1]) - 6)), 0, .8, (0, 0, 255), 2)
    return cv2.resize(im, (480, 480))
errs = []
for i, (pr, g) in enumerate(zip(M[BEST].preds, TEST_GT)):
    r, n = match_image([p for p in pr if p[1] >= 0.25], g)
    tp = sum(t for _, _, t in r); errs.append(((n.sum() - tp) + (len(r) - tp), i))
worst = [i for _, i in sorted(errs, reverse=True)[:6]]
tiles = [draw(TEST_IMGS[i], M[BEST].preds[i], TEST_GT[i]) for i in worst]
cv2.imwrite(f'{OUT}/errors_{BEST}.jpg', np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])]))
# error taxonomy over the whole test split
tax = {'missed': 0, 'wrong_class': 0, 'false_positive_bg': 0, 'correct': 0}
cm = np.array(CMS[BEST]); K = len(FR)
tax['correct'] = int(np.trace(cm[:K, :K])); tax['wrong_class'] = int(cm[:K, :K].sum() - np.trace(cm[:K, :K]))
tax['missed'] = int(cm[:K, K].sum()); tax['false_positive_bg'] = int(cm[K, :K].sum())
emit('ERRORS', {'worst_images': [os.path.basename(TEST_IMGS[i]) for i in worst], 'taxonomy': tax})

# ---------- 4) EigenCAM on the neck outputs of the selected model ----------
def eigencam_maps(rid, paths):
    yolo = YOLO(W(rid)); net = yolo.model.eval(); layers = net.model; det_i = len(layers) - 1
    src = layers[det_i].f  # indices of feature maps feeding the Detect head (P3, P4, P5)
    acts = {}
    hs = [layers[j].register_forward_hook(lambda m, i, o, j=j: acts.__setitem__(j, o)) for j in src]
    outs = []
    for p in paths:
        im0 = cv2.imread(p); im = cv2.resize(im0, (640, 640)); prm = next(net.parameters())
        t = torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).unsqueeze(0).to(prm.device, prm.dtype)
        with torch.no_grad(): net(t)
        cam = np.zeros((640, 640), np.float32)
        for j in src:
            a = acts[j][0].float().cpu().numpy(); C, H, Wd = a.shape
            X = a.reshape(C, -1).T; X = X - X.mean(0)
            _, _, Vt = np.linalg.svd(X, full_matrices=False); c = (X @ Vt[0]).reshape(H, Wd)
            if np.corrcoef(c.ravel(), a.mean(0).ravel())[0, 1] < 0: c = -c
            c = np.maximum(c, 0); c = c / (c.max() + 1e-9); cam += cv2.resize(c, (640, 640))
        cam /= len(src)
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        res = yolo.predict(im, conf=0.25, verbose=False)[0].plot()
        outs.append(np.hstack([cv2.resize(res, (400, 400)), cv2.resize(cv2.addWeighted(im, .55, heat, .45, 0), (400, 400))]))
    for h in hs: h.remove()
    return outs
good = [i for _, i in sorted(errs)[:2]]
cam_imgs = eigencam_maps(BEST, [TEST_IMGS[i] for i in good + worst[:2]])
cv2.imwrite(f'{OUT}/eigencam_{BEST}.jpg', np.vstack(cam_imgs))
emit('EIGENCAM', {'file': f'{OUT}/eigencam_{BEST}.jpg', 'images': [os.path.basename(TEST_IMGS[i]) for i in good + worst[:2]]})

# ---------- 5) deployment: ONNX FP32 vs INT8 (static QDQ), CPU latency and accuracy ----------
import onnx, onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
DEP = f'{OUT}/deploy'; os.makedirs(DEP, exist_ok=True)
fp32 = YOLO(W(BEST)).export(format='onnx', imgsz=640, simplify=True, opset=13, dynamic=False)
fp32_path = f'{DEP}/{BEST}_fp32.onnx'; import shutil; shutil.copy(fp32, fp32_path)
def prep(p):
    im = cv2.resize(cv2.imread(p), (640, 640))[:, :, ::-1]
    return np.ascontiguousarray(im.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
class Calib(CalibrationDataReader):
    def __init__(s, paths, name): s.it = iter([{name: prep(p)} for p in paths])
    def get_next(s): return next(s.it, None)
g = onnx.load(fp32_path); inp = g.graph.input[0].name
det_prefix = f'/model.{len(YOLO(W(BEST)).model.model) - 1}/'
exclude = [n.name for n in g.graph.node if n.name.startswith(det_prefix) and n.op_type != 'Conv']   # keep DFL/decoding in FP32
int8_path = f'{DEP}/{BEST}_int8.onnx'
calib_imgs = random.Random(0).sample(sorted(glob.glob('/content/data_v1/train/images/*')), 100)
quantize_static(fp32_path, int8_path, Calib(calib_imgs, inp), quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_exclude=exclude)
def latency(path, threads, n=40):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=['CPUExecutionProvider']); x = prep(TEST_IMGS[0])
    for _ in range(5): s.run(None, {inp: x})
    ts = []
    for _ in range(n): t0 = time.perf_counter(); s.run(None, {inp: x}); ts.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(ts)), 1)
cpu = [l.split(':')[1].strip() for l in open('/proc/cpuinfo') if 'model name' in l][0]
DEPLOY = {'cpu': cpu, 'n_cpu': os.cpu_count(), 'rows': []}
yaml_v1 = '/content/data_v1/data.yaml'
for name, path in [('PyTorch FP32', W(BEST)), ('ONNX FP32', fp32_path), ('ONNX INT8', int8_path)]:
    row = {'format': name, 'size_MB': round(os.path.getsize(path) / 2**20, 2)}
    if path.endswith('.onnx'):
        for t in (1, 2, 4): row[f'ms_{t}thr'] = latency(path, t)
    else:
        m = YOLO(path); x = cv2.imread(TEST_IMGS[0]); m.predict(x, device='cpu', verbose=False)
        torch.set_num_threads(4); ts = []
        for _ in range(20): t0 = time.perf_counter(); m.predict(x, device='cpu', verbose=False); ts.append((time.perf_counter() - t0) * 1000)
        row['ms_4thr_e2e'] = round(float(np.median(ts)), 1)
    v = YOLO(path, task='detect').val(data=yaml_v1, split='val', imgsz=640, batch=1, device='cpu', verbose=False, plots=False,
                                      project=f'{DEP}/val', name=name.replace(' ', '_'), exist_ok=True)
    row['val_mAP50'] = round(float(v.box.map50), 4); row['val_mAP50_95'] = round(float(v.box.map), 4)
    DEPLOY['rows'].append(row); emit('DEPLOY', row)
json.dump(DEPLOY, open(f'{DEP}/deploy.json', 'w'), indent=1)

# ---------- 6) event-level experiment: temporal aggregation vs per-frame rules ----------
def jitter(im, rng):
    h, w = im.shape[:2]; s = rng.uniform(.9, 1.1); tx, ty = rng.uniform(-.05, .05) * w, rng.uniform(-.05, .05) * h
    A = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-4, 4), s); A[:, 2] += (tx, ty)
    out = cv2.warpAffine(im, A, (w, h), borderMode=cv2.BORDER_REFLECT)
    out = cv2.convertScaleAbs(out, alpha=rng.uniform(.75, 1.25), beta=rng.uniform(-25, 25))
    k = rng.choice([0, 3, 5]);  out = cv2.GaussianBlur(out, (k, k), 0) if k else out
    out = np.clip(out + rng.normal(0, rng.uniform(0, 8), out.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(40, 90))]); return cv2.imdecode(enc, 1)
N_FR = 10
def scores(per):  # s_f(t)
    S = np.zeros((len(per), len(FR)))
    for t, dets in enumerate(per):
        for c, s in dets: S[t, c] = max(S[t, c], s)
    return S
def episodes(rid, imgs, gts, seed):
    m = YOLO(W(rid)); rng = np.random.default_rng(seed); E = []
    for p, g in zip(imgs, gts):
        im = cv2.imread(p); frames = [im] + [jitter(im, rng) for _ in range(N_FR - 1)]
        res = m.predict(frames, conf=0.05, imgsz=RUN[rid]['imgsz'], verbose=False)
        per = [[(FR.index(PHI[m.names[int(c)]]), float(s)) for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())] for r in res]
        E.append((scores(per), {x[0] for x in g}))
    return E
def decide(S, rule, tau, rho, tau_low=0.25):
    if rule == 'single': return set(np.where(S[0] >= tau)[0]), False
    if rule == 'first_hit': return set(np.where((S >= tau).any(0))[0]), False
    a = (S >= tau).mean(0); acc = set(np.where(a >= rho)[0])
    unc = (not acc) and ((S.max(1) >= tau_low).mean() >= rho)
    return acc, unc
def event_metrics(E, rule, tau, rho, idx=None):
    tp = fp = fn = unc = 0
    for k in (range(len(E)) if idx is None else idx):
        S, truth = E[k]; acc, u = decide(S, rule, tau, rho); unc += u
        tp += len(acc & truth); fp += len(acc - truth); fn += len(truth - acc)
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return {'P': P, 'R': R, 'F1': 2 * P * R / max(P + R, 1e-9), 'abstain': unc / len(E if idx is None else idx), 'fp': fp}
EV_VAL = episodes(BEST, VAL_IMGS, VAL_GT, 1); EV_TEST = episodes(BEST, TEST_IMGS, TEST_GT, 2)
grid = [('single', t, 0) for t in np.arange(.1, .9, .05)] + [('first_hit', t, 0) for t in np.arange(.1, .9, .05)] + \
       [('k_of_n', t, r) for t in np.arange(.1, .9, .05) for r in (.2, .3, .4, .5, .6, .7, .8)]
VALTAB = [{'rule': ru, 'tau': round(t, 2), 'rho': r, **event_metrics(EV_VAL, ru, t, r)} for ru, t, r in grid]
json.dump(VALTAB, open(f'{OUT}/events_val_grid.json', 'w'))
def pick(rule):  # criterion fixed in advance: max recall subject to precision >= 0.80 on validation, else max F1
    rows = [x for x in VALTAB if x['rule'] == rule]; ok = [x for x in rows if x['P'] >= .8]
    return max(ok, key=lambda x: (x['R'], x['P'])) if ok else max(rows, key=lambda x: x['F1'])
CHOSEN = {ru: pick(ru) for ru in ('single', 'first_hit', 'k_of_n')}
rng = np.random.default_rng(0); B = 1000; n = len(EV_TEST)
EVT = {}
boots = {ru: [] for ru in CHOSEN}
for b in range(B):
    idx = rng.integers(0, n, n)
    for ru, c in CHOSEN.items(): boots[ru].append(event_metrics(EV_TEST, ru, c['tau'], c['rho'], idx))
for ru, c in CHOSEN.items():
    m = event_metrics(EV_TEST, ru, c['tau'], c['rho'])
    ci = {k: [round(float(np.percentile([x[k] for x in boots[ru]], q)), 3) for q in (2.5, 97.5)] for k in ('P', 'R', 'F1')}
    EVT[ru] = {'tau': c['tau'], 'rho': c['rho'], **{k: round(v, 3) for k, v in m.items()}, 'ci95': ci}
    emit('EVENTS', {'rule': ru, **EVT[ru]})
dF = np.array([x['F1'] for x in boots['k_of_n']]) - np.array([x['F1'] for x in boots['first_hit']])
dP = np.array([x['P'] for x in boots['k_of_n']]) - np.array([x['P'] for x in boots['first_hit']])
EVT['paired_kofn_vs_firsthit'] = {'dF1_ci95': [round(float(np.percentile(dF, q)), 3) for q in (2.5, 97.5)],
                                  'dP_ci95': [round(float(np.percentile(dP, q)), 3) for q in (2.5, 97.5)]}
emit('EVENTS_PAIRED', EVT['paired_kofn_vs_firsthit'])
json.dump(EVT, open(f'{OUT}/events_test.json', 'w'), indent=1)
# precision-recall trade-off on validation for the figure
fig, ax = plt.subplots(figsize=(6, 4.2))
for ru, mk, lab in [('single', 'o', 'один кадр'), ('first_hit', 's', 'перше спрацювання (k = 1)'), ('k_of_n', '^', 'k з N (запропонований)')]:
    rows = [x for x in VALTAB if x['rule'] == ru]
    if ru == 'k_of_n':  # Pareto front over rho
        pts = sorted({(round(x['R'], 3), round(x['P'], 3)) for x in rows}); front = []; best = -1
        for r_, p_ in sorted(pts, key=lambda z: -z[0]):
            if p_ > best: front.append((r_, p_)); best = p_
        xs, ys = zip(*sorted(front))
    else:
        xs, ys = [x['R'] for x in rows], [x['P'] for x in rows]
    ax.plot(xs, ys, marker=mk, ms=4, label=lab)
ax.axhline(.8, ls='--', c='gray', lw=.8); ax.axvline(.6, ls='--', c='gray', lw=.8)
ax.set_xlabel('Повнота подій (recall)'); ax.set_ylabel('Точність подій (precision)'); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{OUT}/events_pr_val.png', dpi=200); plt.close(fig)

# ---------- MLflow ----------
mlflow.set_experiment('waste-cv-diploma')
with mlflow.start_run(run_name=f'EVAL_{BEST}'):
    mlflow.log_params({'best_by_val': BEST, 'bootstrap_B': 1000, 'episode_N': N_FR})
    for rid, t in TEST.items(): mlflow.log_metric(f'test_mAP50_{rid}', t['mAP50'])
    mlflow.log_metric('paired_diff_mAP50', PAIRED['diff'])
    for ru, e in EVT.items():
        if 'P' in e: mlflow.log_metrics({f'event_P_{ru}': e['P'], f'event_R_{ru}': e['R'], f'event_F1_{ru}': e['F1']})
    for r in DEPLOY['rows']: mlflow.log_metric(f"size_MB_{r['format'].replace(' ', '_')}", r['size_MB'])
    mlflow.log_artifacts(OUT, artifact_path='eval')
sync_mlflow()
print('=== CELL3_DONE ===')
