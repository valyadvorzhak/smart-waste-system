# ===== Cell 14: own data, test only (pre-registered 8.12.2026 03:00) — photos, videos, E01 criterion check =====
# Nothing here trains on the own photos or videos. Plan fixed before looking at any result:
#  A. Criterion of p. 1.7 on the TACO test: E10 and E07 versus the baseline E01, paired bootstrap (B = 1000), same run.
#  B. Own photos (Dyplom_photos/<fraction>/<item>/*.jpg) as an independent external test:
#     detectors E01, E07, E10: top-1 fraction per photo at the working threshold 0.25 ('none' if nothing found);
#     accuracy with 95 % CI from a bootstrap over ITEMS (photos of one item are not independent);
#     multi-view episodes (all photos of one item) with the event rules and thresholds chosen on TACO validation (cell 3);
#     sorting-station classifier S3A (5 fractions, film reported separately) on the same photos, criterion >= 0.70.
#  C. Own videos (Dyplom_photos/VID_*.mp4, labels given by the author): frames sampled at 5 fps, detector E07;
#     every video is one episode (all sampled frames); rules: first hit (union) vs k of N with abstention,
#     thresholds from cell 3; outcome per video: correct / wrong / abstain / nothing; descriptive (16 videos).
import os, glob, json, time
import numpy as np, cv2, torch
from ultralytics import YOLO, RTDETR
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir('/content')
ROOT = '/content/drive/MyDrive/Dyplom'; PH = '/content/drive/MyDrive/Dyplom_photos'; OUT = f'{ROOT}/eval/own_test'
os.makedirs(OUT, exist_ok=True)
FR = ['plastic', 'film', 'paper', 'glass', 'metal', 'other']; F5 = ['plastic', 'paper', 'glass', 'metal', 'other']
PHI = {'plastic': 'plastic', 'vinyl': 'film', 'paper': 'paper', 'glass': 'glass', 'can': 'metal', 'cigarette': 'other',
       'food': 'other', 'trash-heap': 'other', 'film': 'film', 'metal': 'metal', 'other': 'other', 'cardboard': 'paper', 'trash': 'other'}
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float), flush=True)
assert os.path.exists('/content/data_v1/data.yaml'), 'спершу запустіть клітинку 1 (дані data_v1)'
W = lambda rid: f'{ROOT}/runs/{rid}/weights/best.pt'
MODELS = {'E01': YOLO(W('E01')), 'E07': YOLO(W('E07')), 'E10': RTDETR(W('E10'))}
EV = json.load(open(f'{ROOT}/eval/events_test.json'))           # rule thresholds chosen on TACO validation (cell 3)
RES = {'ultralytics': __import__('ultralytics').__version__}

# ---------------- A. criterion check on the TACO test ----------------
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
                    v = iou(box, gb)
                    if v >= best_: best_, bj = v, j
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
    def map50(self, idx=None):
        idx = range(len(self.per)) if idx is None else idx
        cl, cf, tp, ngt = [], [], [], np.zeros(len(FR), int)
        for i in idx:
            r, n = self.per[i]; ngt += n
            for c, s, t in r: cl.append(c); cf.append(s); tp.append(t)
        cl, cf, tp = np.array(cl, int), np.array(cf), np.array(tp)
        return float(np.nanmean([ap101(cf[cl == c], tp[cl == c], ngt[c]) for c in range(len(FR))]))
def boxes(model, img):
    with torch.inference_mode():
        b = model.predict(img, conf=0.001, iou=0.6, imgsz=640, verbose=False, max_det=300)[0].boxes
    return [(FR.index(PHI[model.names[int(c)]]), float(s), tuple(map(float, xy))) for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())]
TI, TG = load_split('test')
M = {k: Matched([boxes(m, p) for p in TI], TG) for k, m in MODELS.items()}
rng = np.random.default_rng(0); n = len(TI); BV = np.zeros((1000, 3))
for b in range(1000):
    idx = rng.integers(0, n, n); BV[b] = [M[k].map50(idx) for k in ('E01', 'E07', 'E10')]
ci = lambda a: [round(float(np.percentile(a, q)), 4) for q in (2.5, 97.5)]
A = {k: {'mAP50': round(M[k].map50(), 4), 'ci95': ci(BV[:, i])} for i, k in enumerate(('E01', 'E07', 'E10'))}
for i, k in ((1, 'E07'), (2, 'E10')):
    d = BV[:, i] - BV[:, 0]
    A[f'{k}_minus_E01'] = {'diff': round(A[k]['mAP50'] - A['E01']['mAP50'], 4), 'ci95': ci(d),
                           'criterion_met': bool(A[k]['mAP50'] - A['E01']['mAP50'] >= 0.05 and np.percentile(d, 2.5) > 0)}
RES['A_criterion'] = A; emit('A_CRITERION', A)

# ---------------- B. own photos ----------------
EXT = ('.jpg', '.jpeg', '.png', '.webp')
data = []                                                            # (path, fraction, item)
for f in FR:
    for d in sorted(x for x in glob.glob(f'{PH}/{f}/*') if os.path.isdir(x)):
        for p in sorted(glob.glob(f'{d}/*')):
            if p.lower().endswith(EXT): data.append((p, f, f'{f}/{os.path.basename(d)}'))
inv = {f: {'photos': sum(1 for x in data if x[1] == f), 'items': len({x[2] for x in data if x[1] == f})} for f in FR}
RES['B_inventory'] = inv; emit('B_INVENTORY', inv)
def small(p, side=1280):                                             # phone photos are 12+ Mpx: resize once, in memory
    im = cv2.imread(p); h, w = im.shape[:2]; s = side / max(h, w)
    return cv2.resize(im, (int(w * s), int(h * s))) if s < 1 else im
IMGS = [small(p) for p, _, _ in data]
truth = [f for _, f, _ in data]; items = [u for _, _, u in data]
uniq = sorted(set(items)); by_item = {u: [i for i, x in enumerate(items) if x == u] for u in uniq}
def S_of(dets):
    s = np.zeros(len(FR))
    for c, conf, _ in dets: s[c] = max(s[c], conf)
    return s
def top(S, tau=0.25): return FR[int(S.argmax())] if S.max() >= tau else 'none'
PS = {k: [S_of(boxes(m, im)) for im in IMGS] for k, m in MODELS.items()}
def acc_items(k, idx): return float(np.mean([top(PS[k][i]) == truth[i] for i in idx]))
def boot_items(fn, B=1000, seed=0):
    r = np.random.default_rng(seed); vals = []
    for _ in range(B):
        idx = [i for u in r.choice(uniq, len(uniq)) for i in by_item[u]]; vals.append(fn(idx))
    return [round(float(np.percentile(vals, q)), 3) for q in (2.5, 97.5)]
B_ = {}
for k in MODELS:
    allidx = range(len(data))
    B_[k] = {'photo_acc': round(acc_items(k, allidx), 3), 'ci95_items': boot_items(lambda idx: acc_items(k, idx)),
             'found_rate': round(float(np.mean([top(PS[k][i]) != 'none' for i in allidx])), 3),
             'per_fraction': {f: {'acc': round(float(np.mean([top(PS[k][i]) == f for i in allidx if truth[i] == f])), 3),
                                  'items': inv[f]['items']} for f in FR if inv[f]['items']},
             'item_majority_acc': round(float(np.mean([max(FR + ['none'], key=lambda c: sum(top(PS[k][i]) == c for i in by_item[u])) == truth[by_item[u][0]] for u in uniq])), 3)}
    L = FR + ['none']; cm = np.zeros((len(FR), len(L)), int)
    for i in range(len(data)): cm[FR.index(truth[i]), L.index(top(PS[k][i]))] += 1
    B_[k]['cm'] = {'labels': L, 'rows': FR, 'cm': cm.tolist()}
    emit('B_PHOTOS', {'model': k, **{x: y for x, y in B_[k].items() if x != 'cm'}})
# multi-view episodes = all photos of one item (E07, thresholds from cell 3)
def decide(S, rule, tau, rho, tau_low=0.25):
    if rule == 'single': return set(np.where(S[0] >= tau)[0]), False
    if rule == 'first_hit': return set(np.where((S >= tau).any(0))[0]), False
    a = (S >= tau).mean(0); acc = set(np.where(a >= rho)[0]); return acc, (not acc) and ((S.max(1) >= tau_low).mean() >= rho)
def outcome(S, t, rule):
    c = EV[rule]; a, u = decide(S, rule, c['tau'], c['rho'])
    if a == {t}: return 'correct'
    if a - {t}: return 'wrong'
    return 'abstain' if u else 'nothing'
EPI = {}
for rule in ('single', 'first_hit', 'k_of_n'):
    oc = [outcome(np.array([PS['E07'][i] for i in by_item[u]]), FR.index(truth[by_item[u][0]]), rule) for u in uniq]
    EPI[rule] = {o: oc.count(o) for o in ('correct', 'wrong', 'abstain', 'nothing')}
B_['episodes_E07'] = EPI; emit('B_EPISODES', EPI)
# sorting-station classifier S3A
cls = YOLO(W('S3A')); names = [cls.names[i] for i in range(len(cls.names))]
cpred = [names[int(r.probs.top1)] for i in range(0, len(IMGS), 32) for r in cls.predict(IMGS[i:i + 32], imgsz=224, verbose=False)]
i5 = [i for i in range(len(data)) if truth[i] in F5]
if i5:
    acc5 = float(np.mean([cpred[i] == truth[i] for i in i5]))
    r = np.random.default_rng(0); u5 = sorted({items[i] for i in i5}); g5 = {u: [i for i in i5 if items[i] == u] for u in u5}
    bs = [float(np.mean([cpred[i] == truth[i] for u in r.choice(u5, len(u5)) for i in g5[u]])) for _ in range(1000)]
    B_['S3A'] = {'acc': round(acc5, 3), 'ci95_items': [round(float(np.percentile(bs, q)), 3) for q in (2.5, 97.5)],
                 'criterion_0.70_met': acc5 >= 0.70,
                 'per_fraction': {f: round(float(np.mean([cpred[i] == f for i in i5 if truth[i] == f])), 3) for f in F5 if any(truth[i] == f for i in i5)},
                 'film_predicted_as': {c: sum(1 for i in range(len(data)) if truth[i] == 'film' and cpred[i] == c) for c in F5}}
    emit('B_S3A', B_['S3A'])
RES['B_photos'] = B_

# ---------------- C. own videos ----------------
LAB = {"VID_20261207_165808.mp4": "plastic/12", "VID_20261207_165824.mp4": "plastic/12", "VID_20261207_165854.mp4": "plastic/13",
       "VID_20261207_165942.mp4": "metal/02", "VID_20261207_170006.mp4": "metal/02", "VID_20261207_170226.mp4": "glass/06",
       "VID_20261207_170244.mp4": "glass/06", "VID_20261207_170344.mp4": "other/02", "VID_20261207_170403.mp4": "metal/03",
       "VID_20261207_170421.mp4": "metal/03", "VID_20261207_170508.mp4": "metal/05", "VID_20261207_170540.mp4": "paper/02",
       "VID_20261207_170556.mp4": "paper/02", "VID_20261207_170605.mp4": "paper/01", "VID_20261207_170626.mp4": "paper/01", "VID_20261207_170741.mp4": "paper/02"}
VID = {}; sheet = []
for name in sorted(glob.glob(f'{PH}/VID_*.mp4')):
    base = os.path.basename(name); cap = cv2.VideoCapture(name); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps / 5))); k = 0; frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        if k % step == 0:
            h, w = fr.shape[:2]; s = 960 / max(h, w); frames.append(cv2.resize(fr, (int(w * s), int(h * s))) if s < 1 else fr)
        k += 1
    cap.release()
    S = np.array([S_of(boxes(MODELS['E07'], f)) for f in frames]) if frames else np.zeros((0, len(FR)))
    best_i = int(S.max(1).argmax()) if len(S) else 0
    if frames: sheet.append((base, frames[best_i], S[best_i]))
    if base not in LAB:
        VID[base] = {'label': None, 'frames': len(frames), 'duration_s': round(k / fps, 1)}; continue
    t = FR.index(LAB[base].split('/')[0])
    VID[base] = {'label': LAB[base], 'frames': len(frames), 'duration_s': round(k / fps, 1),
                 'frames_with_detection': int((S.max(1) >= 0.25).sum()) if len(S) else 0,
                 'frame_top1_correct': int(sum(top(s) == FR[t] for s in S)),
                 **{rule: outcome(S, t, rule) for rule in ('first_hit', 'k_of_n')}}
    emit('C_VIDEO', {base: VID[base]})
lab = [v for v in VID.values() if v['label']]
RES['C_videos'] = {'per_video': VID, 'summary': {rule: {o: sum(1 for v in lab if v[rule] == o) for o in ('correct', 'wrong', 'abstain', 'nothing')}
                                                 for rule in ('first_hit', 'k_of_n')}, 'n_labelled': len(lab)}
emit('C_SUMMARY', RES['C_videos']['summary'])
# contact sheet: the frame with the strongest detection from every video (for the author and the thesis figure)
if sheet:
    cols = 4; rows = (len(sheet) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    for ax in np.array(axs).ravel(): ax.axis('off')
    for ax, (base, fr, s) in zip(np.array(axs).ravel(), sheet):
        ax.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)); ax.set_title(f"{base[13:19]} {LAB.get(base, '?')} → {top(s)} {s.max():.2f}", fontsize=8)
    fig.tight_layout(); fig.savefig(f'{OUT}/videos_sheet.jpg', dpi=110); plt.close(fig)

# ---------------- D. GPU latency (batch 1, 640 px, PyTorch FP32), for the industrial scenario ----------------
if torch.cuda.is_available():
    def gpu_ms(model, n=50):
        ims = TI[:n]
        for p in ims[:10]: model.predict(p, imgsz=640, device=0, verbose=False)           # warm-up
        t = []
        for p in ims:
            torch.cuda.synchronize(); t0 = time.perf_counter(); model.predict(p, imgsz=640, device=0, verbose=False)
            torch.cuda.synchronize(); t.append((time.perf_counter() - t0) * 1000)
        return round(float(np.median(t)), 1)
    RES['D_gpu_ms_median'] = {k: gpu_ms(m) for k, m in MODELS.items()}
    RES['D_gpu'] = torch.cuda.get_device_name(0)
    emit('D_GPU', {'ms': RES['D_gpu_ms_median'], 'gpu': RES['D_gpu']})
json.dump(RES, open(f'{OUT}/own_test.json', 'w'), ensure_ascii=False, indent=1)
emit('DONE', {'saved': f'{OUT}/own_test.json'}); print('=== END ===')
