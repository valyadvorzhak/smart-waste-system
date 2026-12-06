# ===== Cell 10: Study 2 (pre-registered 6.12.2026 15:15): two-stage pipeline
# stage 1 – class-agnostic "waste" detector (TACO v1 train, same data as E02); stage 2 – fraction classifier on crops.
# Every stage-1 box is emitted for all 6 fractions with score = det_conf * p_class. One evaluation on the TACO test.
import os, glob, json, random, shutil, time
import numpy as np, cv2, torch, yaml, mlflow
from ultralytics import YOLO
os.chdir('/content')
ROOT = '/content/drive/MyDrive/Dyplom'; OUT = f'{ROOT}/eval/study2'; os.makedirs(OUT, exist_ok=True)
FR = ['plastic', 'film', 'paper', 'glass', 'metal', 'other']
PHI = {'plastic': 'plastic', 'vinyl': 'film', 'paper': 'paper', 'glass': 'glass', 'can': 'metal', 'cigarette': 'other',
       'food': 'other', 'trash-heap': 'other', 'film': 'film', 'metal': 'metal', 'other': 'other', 'cardboard': 'paper', 'trash': 'other'}
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float))
assert os.path.isdir('/content/data_v1/train/images'), 'run cell 1 first (data_v1)'

# ---------- helpers (same evaluator as cell 3) ----------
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
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre))); x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))
class Matched:
    def __init__(self, preds, gts): self.per = [match_image(p, g) for p, g in zip(preds, gts)]
    def metrics(self, idx=None, op=0.25):
        idx = range(len(self.per)) if idx is None else idx; cl, cf, tp, ngt = [], [], [], np.zeros(len(FR), int)
        for i in idx:
            r, n = self.per[i]; ngt += n
            for c, s, t in r: cl.append(c); cf.append(s); tp.append(t)
        cl, cf, tp = np.array(cl, int), np.array(cf), np.array(tp)
        aps = [ap101(cf[cl == c], tp[cl == c], ngt[c]) for c in range(len(FR))]; sel = cf >= op
        return {'mAP50': float(np.nanmean(aps)), 'P': float(tp[sel].sum() / max(sel.sum(), 1)),
                'R': float(tp[sel].sum() / max(ngt.sum(), 1)), 'AP50': dict(zip(FR, aps))}
def predict_det(weights, imgs, conf=0.001, sz=640):
    m = YOLO(weights); out = []
    for r in m.predict(imgs, conf=conf, iou=0.6, imgsz=sz, verbose=False, stream=True, max_det=300):
        b = r.boxes
        out.append([(FR.index(PHI[m.names[int(c)]]), float(s), tuple(map(float, xy))) for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())])
    return out
VAL_IMGS, VAL_GT = load_split('valid'); TEST_IMGS, TEST_GT = load_split('test')

# ---------- stage 1: class-agnostic detector ----------
AG = '/content/data_agn'
for sp in ('train', 'valid', 'test'):
    os.makedirs(f'{AG}/{sp}/images', exist_ok=True); os.makedirs(f'{AG}/{sp}/labels', exist_ok=True)
    for p in glob.glob(f'/content/data_v1/{sp}/images/*'):
        d = f'{AG}/{sp}/images/' + os.path.basename(p)
        if not os.path.exists(d): os.link(p, d)
    for lf in glob.glob(f'/content/data_v1/{sp}/labels/*.txt'):
        open(f'{AG}/{sp}/labels/' + os.path.basename(lf), 'w').write(''.join('0 ' + ' '.join(l.split()[1:]) + '\n' for l in open(lf) if l.strip()))
open(f'{AG}/data.yaml', 'w').write(f'path: {AG}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames:\n  0: waste\n')
S1 = {}
for rid, w in (('S2A', 'yolov8n.pt'), ('S2B', 'yolov8s.pt')):
    if not os.path.exists(f'{ROOT}/runs/{rid}/weights/best.pt'):
        last = f'{ROOT}/runs/{rid}/weights/last.pt'
        if os.path.exists(last): YOLO(last).train(resume=True)
        else: YOLO(w).train(data=f'{AG}/data.yaml', epochs=100, imgsz=640, batch=16, patience=20, seed=0, deterministic=True,
                            project=f'{ROOT}/runs', name=rid, exist_ok=True, verbose=False, plots=True, save_period=10)
    v = YOLO(f'{ROOT}/runs/{rid}/weights/best.pt').val(data=f'{AG}/data.yaml', split='val', imgsz=640, verbose=False, plots=False,
                                                        project=f'{ROOT}/runs', name=rid + '_val', exist_ok=True)
    S1[rid] = {'val_mAP50_agnostic': round(float(v.box.map50), 4), 'P': round(float(v.box.mp), 3), 'R': round(float(v.box.mr), 3)}
    emit('STAGE1', {'id': rid, **S1[rid]})
DET = max(S1, key=lambda k: S1[k]['val_mAP50_agnostic']); emit('STAGE1_CHOSEN', DET)

# ---------- stage 2: fraction classifier on crops ----------
def crops_from(split, dst, pad=0.10, min_side=12):
    n = 0
    for p, g in zip(*load_split(split)):
        im = cv2.imread(p); H, W = im.shape[:2]
        for k, (c, x1, y1, x2, y2) in enumerate(g):
            if min(x2 - x1, y2 - y1) < min_side: continue
            px, py = (x2 - x1) * pad, (y2 - y1) * pad
            cr = im[max(0, int(y1 - py)):min(H, int(y2 + py)), max(0, int(x1 - px)):min(W, int(x2 + px))]
            os.makedirs(f'{dst}/{FR[c]}', exist_ok=True); cv2.imwrite(f'{dst}/{FR[c]}/{os.path.splitext(os.path.basename(p))[0]}_{k}.jpg', cr); n += 1
    return n
CL = '/content/cls_taco'
if not os.path.isdir(f'{CL}/train'):
    nt = crops_from('train', f'{CL}/train'); nv = crops_from('valid', f'{CL}/val')
    emit('CROPS', {'train': nt, 'val': nv})
for f in FR: os.makedirs(f'{CL}/val/{f}', exist_ok=True); os.makedirs(f'{CL}/train/{f}', exist_ok=True)
CL2 = '/content/cls_taco_trashnet'   # variant (b): + TrashNet train images (whole image = one object)
if not os.path.isdir(f'{CL2}/train'):
    shutil.copytree(CL, CL2)
    for lf in glob.glob('/content/trashnet_yolo/train/labels/*.txt'):
        c = int(open(lf).read().split()[0]); img = lf.replace('/labels/', '/images/').replace('.txt', '.jpg')
        if os.path.exists(img): shutil.copy(img, f'{CL2}/train/{FR[c]}/tn_' + os.path.basename(img))
S2 = {}
for rid, data in (('S2C', CL), ('S2D', CL2)):
    if not os.path.exists(f'{ROOT}/runs/{rid}/weights/best.pt'):
        YOLO('yolov8n-cls.pt').train(data=data, epochs=30, imgsz=224, batch=64, seed=0, deterministic=True,
                                     project=f'{ROOT}/runs', name=rid, exist_ok=True, verbose=False, plots=True)
    v = YOLO(f'{ROOT}/runs/{rid}/weights/best.pt').val(data=data, split='val', imgsz=224, verbose=False, plots=False,
                                                        project=f'{ROOT}/runs', name=rid + '_val', exist_ok=True)
    S2[rid] = {'val_top1': round(float(v.top1), 4)}; emit('STAGE2', {'id': rid, **S2[rid]})
CLS = max(S2, key=lambda k: S2[k]['val_top1']); emit('STAGE2_CHOSEN', CLS)

# ---------- combined pipeline ----------
det = YOLO(f'{ROOT}/runs/{DET}/weights/best.pt'); cls = YOLO(f'{ROOT}/runs/{CLS}/weights/best.pt')
cls_idx = [FR.index(cls.names[i]) for i in range(len(cls.names))]
def two_stage(imgs, conf=0.001, pad=0.10):
    out = []
    for p in imgs:
        im = cv2.imread(p); H, W = im.shape[:2]
        r = det.predict(im, conf=conf, iou=0.6, imgsz=640, verbose=False, max_det=300)[0]
        boxes = r.boxes.xyxy.cpu().numpy(); sc = r.boxes.conf.cpu().numpy(); res = []
        if len(boxes):
            crops = []
            for x1, y1, x2, y2 in boxes:
                px, py = (x2 - x1) * pad, (y2 - y1) * pad
                c = im[max(0, int(y1 - py)):min(H, int(y2 + py)), max(0, int(x1 - px)):min(W, int(x2 + px))]
                crops.append(c if c.size else im)
            probs = []
            for i in range(0, len(crops), 128):
                probs += [q.probs.data.cpu().numpy() for q in cls.predict(crops[i:i + 128], imgsz=224, verbose=False)]
            for b, s, pr in zip(boxes, sc, probs):
                for j, pj in enumerate(pr): res.append((cls_idx[j], float(s * pj), tuple(map(float, b))))
        out.append(res)
    return out
t0 = time.time(); PV = two_stage(VAL_IMGS); vm = Matched(PV, VAL_GT).metrics(); tval = (time.time() - t0) / len(VAL_IMGS)
emit('PIPE_VAL', {'det': DET, 'cls': CLS, 'val_mAP50': round(vm['mAP50'], 4), 's_per_img': round(tval, 3)})
PT = two_stage(TEST_IMGS); MT = Matched(PT, TEST_GT)
ME = Matched(predict_det(f'{ROOT}/runs/E01/weights/best.pt', TEST_IMGS), TEST_GT)
rng = np.random.default_rng(0); n = len(TEST_IMGS); V = []
for _ in range(1000):
    idx = rng.integers(0, n, n); V.append((MT.metrics(idx)['mAP50'], ME.metrics(idx)['mAP50']))
V = np.array(V); mt = MT.metrics(); me = ME.metrics()
lo, hi = np.percentile(V[:, 0] - V[:, 1], [2.5, 97.5])
RES = {'det': DET, 'cls': CLS, 'stage1': S1, 'stage2': S2, 'val_mAP50': round(vm['mAP50'], 4),
       'test_mAP50': round(mt['mAP50'], 4), 'test_ci95': [round(float(np.percentile(V[:, 0], q)), 4) for q in (2.5, 97.5)],
       'P': round(mt['P'], 3), 'R': round(mt['R'], 3), 'AP50': {k: (None if np.isnan(v) else round(v, 4)) for k, v in mt['AP50'].items()},
       'E01_test_mAP50': round(me['mAP50'], 4), 'diff': round(mt['mAP50'] - me['mAP50'], 4), 'diff_ci95': [round(float(lo), 4), round(float(hi), 4)],
       'criterion_met': bool(mt['mAP50'] - me['mAP50'] >= 0.05 and lo > 0)}
emit('STUDY2', RES); json.dump(RES, open(f'{OUT}/study2.json', 'w'), indent=1)
(os.path.exists('/content/mlflow.db') or not os.path.exists(f'{ROOT}/mlflow/mlflow.db') or shutil.copy(f'{ROOT}/mlflow/mlflow.db', '/content/mlflow.db'))
mlflow.set_tracking_uri('sqlite:////content/mlflow.db'); mlflow.set_experiment('waste-cv-diploma')
with mlflow.start_run(run_name='STUDY2_two_stage'):
    mlflow.log_params({'det': DET, 'cls': CLS}); mlflow.log_metrics({'test_mAP50': RES['test_mAP50'], 'diff_vs_E01': RES['diff'], 'val_mAP50': RES['val_mAP50']})
os.makedirs(f'{ROOT}/mlflow', exist_ok=True); shutil.copy('/content/mlflow.db', f'{ROOT}/mlflow/mlflow.db')
print('=== CELL10_DONE ===')
