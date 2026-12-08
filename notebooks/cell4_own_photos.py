# ===== Cell 4: own photos as an independent external test (Ukrainian data) + real multi-view episodes
# + fine-tuning with a grouped (by item) split. Folder: MyDrive/Dyplom_photos/<class>/*.jpg
import os, glob, json, time, random, shutil, subprocess
import numpy as np, cv2, yaml, mlflow
from PIL import Image, ExifTags
from ultralytics import YOLO, YOLOWorld
os.chdir('/content')
ROOT = '/content/drive/MyDrive/Dyplom'; PH = '/content/drive/MyDrive/Dyplom_photos'; OUT = f'{ROOT}/eval/own'
os.makedirs(OUT, exist_ok=True)
os.environ['MLFLOW_TRACKING_URI'] = 'sqlite:////content/mlflow.db'
FR = ['plastic', 'film', 'paper', 'glass', 'metal', 'other']
PHI = {'plastic': 'plastic', 'vinyl': 'film', 'paper': 'paper', 'glass': 'glass', 'can': 'metal', 'cigarette': 'other',
       'food': 'other', 'trash-heap': 'other', 'film': 'film', 'metal': 'metal', 'other': 'other', 'cardboard': 'paper', 'trash': 'other'}
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float))
runs = [json.loads(l) for l in open(f'{ROOT}/experiments.jsonl')]; RUN = {r['id']: r for r in runs}
BEST = max([r for r in runs if r['data'] != 'taco'], key=lambda r: r['mAP50'])['id']
W = lambda rid: f'{ROOT}/runs/{rid}/weights/best.pt'

# ---------- 1) inventory and grouping into items (4 consecutive shots of one item) ----------
def shot_time(p):
    try:
        ex = Image.open(p)._getexif() or {}
        tags = {ExifTags.TAGS.get(k, k): v for k, v in ex.items()}
        s = tags.get('DateTimeOriginal') or tags.get('DateTime')
        if s: return time.mktime(time.strptime(s, '%Y:%m:%d %H:%M:%S'))
    except Exception: pass
    return os.path.getmtime(p)
EXT = ('.jpg', '.jpeg', '.png', '.webp')   # HEIC is not readable by OpenCV: export as JPEG
data = []   # (path, fraction, item_id)
for f in FR:
    # option 1: one subfolder per item (glass/item01/*.jpg) – the item is the subfolder
    subs = sorted(d for d in glob.glob(f'{PH}/{f}/*') if os.path.isdir(d))
    for d in subs:
        for p in sorted(p for p in glob.glob(f'{d}/*') if p.lower().endswith(EXT)):
            data.append((p, f, f'{f}_{os.path.basename(d)}'))
    # option 2: photos directly in the class folder – 4 consecutive shots (by EXIF time) form an item
    ps = sorted([p for p in glob.glob(f'{PH}/{f}/*') if p.lower().endswith(EXT)], key=lambda p: (shot_time(p), p))
    item, prev = 0, None
    for k, p in enumerate(ps):
        t = shot_time(p)
        # new item every 4 shots, or after a pause longer than 60 s
        if k and (k % 4 == 0 or (prev is not None and t - prev > 60)): item += 1
        data.append((p, f, f'{f}_{item:03d}')); prev = t
inv = {f: {'images': sum(1 for d in data if d[1] == f), 'items': len({d[2] for d in data if d[1] == f})} for f in FR}
emit('OWN_INVENTORY', inv)
assert data, 'no photos found in Dyplom_photos/<class>/'

# ---------- 2) external test of the existing models (no training on these photos) ----------
def run_model(rid, paths, conf=0.05):
    m = YOLO(W(rid)); out = []
    for i in range(0, len(paths), 16):
        for r in m.predict(paths[i:i + 16], conf=conf, imgsz=RUN[rid]['imgsz'], verbose=False):
            out.append([(PHI[m.names[int(c)]], float(s)) for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())])
    return out
paths = [d[0] for d in data]; truth = [d[1] for d in data]; items = [d[2] for d in data]
PRED = {rid: run_model(rid, paths) for rid in ['E01', BEST]}
def top(dets, tau):
    d = [x for x in dets if x[1] >= tau]
    return max(d, key=lambda x: x[1])[0] if d else 'none'
def img_metrics(pred, idx, tau=0.25):
    acc = np.mean([top(pred[i], tau) == truth[i] for i in idx]); det = np.mean([top(pred[i], tau) != 'none' for i in idx])
    return acc, det
uniq = sorted(set(items)); by_item = {u: [i for i, x in enumerate(items) if x == u] for u in uniq}
def cluster_boot(fn, B=1000, seed=0):  # bootstrap over ITEMS (photos of one item are not independent)
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        idx = [i for u in rng.choice(uniq, len(uniq)) for i in by_item[u]]; vals.append(fn(idx))
    return np.percentile(vals, [2.5, 97.5], axis=0)
EXT_RES = {}
for rid in PRED:
    acc, det = img_metrics(PRED[rid], range(len(data)))
    ci = cluster_boot(lambda idx: img_metrics(PRED[rid], idx))
    per = {f: round(float(np.mean([top(PRED[rid][i], .25) == f for i in range(len(data)) if truth[i] == f])), 3) for f in FR if f in truth}
    EXT_RES[rid] = {'top1_acc': round(float(acc), 3), 'acc_ci95': [round(float(ci[0][0]), 3), round(float(ci[1][0]), 3)],
                    'detected_rate': round(float(det), 3), 'per_class_acc': per}
    emit('OWN_EXTERNAL', {'model': rid, **EXT_RES[rid]})
d = cluster_boot(lambda idx: np.mean([top(PRED[BEST][i], .25) == truth[i] for i in idx]) - np.mean([top(PRED['E01'][i], .25) == truth[i] for i in idx]))
emit('OWN_PAIRED_ACC', {'best_minus_E01_ci95': [round(float(d[0]), 3), round(float(d[1]), 3)]})
# confusion (true fraction x predicted top fraction / none)
L = FR + ['none']; cm = np.zeros((len(FR), len(L)), int)
for i in range(len(data)): cm[FR.index(truth[i]), L.index(top(PRED[BEST][i], .25))] += 1
emit('OWN_CM', {'labels': L, 'cm': cm.tolist()})

# ---------- 3) real multi-view episodes: the 4 shots of an item form an episode ----------
def S_of(dets):
    s = np.zeros(len(FR))
    for f, c in dets: s[FR.index(f)] = max(s[FR.index(f)], c)
    return s
EP = [(np.array([S_of(PRED[BEST][i]) for i in by_item[u]]), {FR.index(truth[by_item[u][0]])}) for u in uniq]
ev = json.load(open(f'{ROOT}/eval/events_test.json'))     # thresholds chosen on TACO validation in cell 3
def decide(S, rule, tau, rho, tau_low=0.25):
    if rule == 'single': return set(np.where(S[0] >= tau)[0]), False
    if rule == 'first_hit': return set(np.where((S >= tau).any(0))[0]), False
    a = (S >= tau).mean(0); acc = set(np.where(a >= rho)[0]); return acc, (not acc) and ((S.max(1) >= tau_low).mean() >= rho)
def evm(rule, tau, rho, idx=None):
    tp = fp = fn = unc = 0; idx = range(len(EP)) if idx is None else idx
    for k in idx:
        S, t = EP[k]; a, u = decide(S, rule, tau, rho); unc += u; tp += len(a & t); fp += len(a - t); fn += len(t - a)
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); return {'P': P, 'R': R, 'F1': 2 * P * R / max(P + R, 1e-9), 'abstain': unc / len(idx)}
OWN_EV = {}
for ru in ('single', 'first_hit', 'k_of_n'):
    c = ev[ru]; m = evm(ru, c['tau'], c['rho'])
    rng = np.random.default_rng(0); bs = [evm(ru, c['tau'], c['rho'], rng.integers(0, len(EP), len(EP))) for _ in range(1000)]
    OWN_EV[ru] = {**{k: round(v, 3) for k, v in m.items()}, 'ci95': {k: [round(float(np.percentile([b[k] for b in bs], q)), 3) for q in (2.5, 97.5)] for k in ('P', 'R', 'F1')}}
    emit('OWN_EVENTS', {'rule': ru, 'tau': c['tau'], 'rho': c['rho'], **OWN_EV[ru]})

# ---------- 4) fine-tuning with a grouped split (items never shared between train and test) ----------
rng = random.Random(0); tr_items, te_items = set(), set()
for f in FR:
    us = sorted({u for u in uniq if u.startswith(f + '_')}); rng.shuffle(us); k = len(us) // 2
    tr_items |= set(us[:k]); te_items |= set(us[k:])
world = YOLOWorld('yolov8s-worldv2.pt'); world.set_classes(['bottle', 'can', 'box', 'paper', 'glass jar', 'plastic bag', 'trash', 'cup', 'wrapper'])
def autobox(p):
    im = cv2.imread(p); h, w = im.shape[:2]
    r = world.predict(im, conf=0.05, verbose=False)[0]
    if len(r.boxes):
        b = r.boxes.xyxy[r.boxes.conf.argmax()].tolist()
    else:  # Otsu fallback
        g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        x, y, bw, bh = cv2.boundingRect(max(cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)); b = [x, y, x + bw, y + bh]
    return ((b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h)
OD = '/content/own_yolo'
for sp in ('train', 'test'):
    os.makedirs(f'{OD}/{sp}/images', exist_ok=True); os.makedirs(f'{OD}/{sp}/labels', exist_ok=True)
for p, f, u in data:
    sp = 'train' if u in tr_items else 'test'; name = f'{u}_{os.path.basename(p)}'
    im = cv2.imread(p); h, w = im.shape[:2]; s = 1280 / max(h, w)
    if s < 1: im = cv2.resize(im, (int(w * s), int(h * s)))
    cv2.imwrite(f'{OD}/{sp}/images/{os.path.splitext(name)[0]}.jpg', im)
    x, y, bw, bh = autobox(p)
    open(f'{OD}/{sp}/labels/{os.path.splitext(name)[0]}.txt', 'w').write(f'{FR.index(f)} {x:.5f} {y:.5f} {bw:.5f} {bh:.5f}\n')
# train list = previous best training data + own train items; validation stays TACO valid (model selection unchanged)
dy = f"/content/data_v2/{RUN[BEST]['data']}" if RUN[BEST]['data'].endswith('.yaml') else '/content/data_v1/data.yaml'
by = yaml.safe_load(open(dy)); tr = by['train']
base_train = [tr if os.path.isabs(tr) else os.path.join(by.get('path', ''), tr)]
lst = '/content/own_train.txt'
own_imgs = sorted(glob.glob(f'{OD}/train/images/*.jpg'))
open(lst, 'w').write('\n'.join(own_imgs * 3) + '\n')    # own photos repeated x3 (small set)
yaml.safe_dump({'path': '/', 'train': base_train + [lst], 'val': '/content/data_v1/valid/images', 'names': {i: n for i, n in enumerate(FR)}},
               open('/content/own_ft.yaml', 'w'))
rid = 'OWN_FT'   # was 'E10' before 8.12.2026; renamed so that it cannot clash with E10 = RT-DETR (cell 13)
if not os.path.exists(f'{ROOT}/runs/{rid}/weights/best.pt'):
    YOLO(W(BEST)).train(data='/content/own_ft.yaml', epochs=30, imgsz=640, batch=16, patience=10, seed=0, deterministic=True,
                        lr0=0.002, project=f'{ROOT}/runs', name=rid, exist_ok=True, verbose=False, plots=True, save_period=10)
te_idx = [i for i, u in enumerate(items) if u in te_items]
m10 = YOLO(f'{ROOT}/runs/{rid}/weights/best.pt'); P10 = []
for i in range(0, len(paths), 16):
    for r in m10.predict(paths[i:i + 16], conf=0.05, imgsz=640, verbose=False):
        P10.append([(PHI[m10.names[int(c)]], float(s)) for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())])
uniq_te = sorted(te_items)
def boot_te(fn, B=1000):
    g = np.random.default_rng(1); v = []
    for _ in range(B):
        idx = [i for u in g.choice(uniq_te, len(uniq_te)) for i in by_item[u]]; v.append(fn(idx))
    return np.percentile(v, [2.5, 97.5])
a_before = np.mean([top(PRED[BEST][i], .25) == truth[i] for i in te_idx]); a_after = np.mean([top(P10[i], .25) == truth[i] for i in te_idx])
dci = boot_te(lambda idx: np.mean([top(P10[i], .25) == truth[i] for i in idx]) - np.mean([top(PRED[BEST][i], .25) == truth[i] for i in idx]))
v10 = m10.val(data='/content/data_v1/data.yaml', split='val', imgsz=640, batch=16, verbose=False, plots=False, project=f'{ROOT}/runs', name=rid + '_val', exist_ok=True)
FT = {'test_items': len(uniq_te), 'test_images': len(te_idx), 'acc_before': round(float(a_before), 3), 'acc_after': round(float(a_after), 3),
      'diff_ci95': [round(float(dci[0]), 3), round(float(dci[1]), 3)], 'taco_val_mAP50_after': round(float(v10.box.map50), 4)}
emit('OWN_FINETUNE', FT)
open(f'{ROOT}/experiments.jsonl', 'a').write(json.dumps({'id': rid, 'model': f'{BEST}+own', 'data': 'own_ft', 'epochs_max': 30, 'imgsz': 640,
    'P': round(float(v10.box.mp), 4), 'R': round(float(v10.box.mr), 4), 'mAP50': round(float(v10.box.map50), 4), 'mAP50_95': round(float(v10.box.map), 4)}) + '\n')

# ---------- 5) examples figure: own photos with predictions (before / after fine-tuning) ----------
ex = []
for f in FR:
    ids = [i for i in te_idx if truth[i] == f][:1]
    for i in ids:
        a = YOLO(W(BEST)).predict(paths[i], conf=.25, verbose=False)[0].plot(); b = m10.predict(paths[i], conf=.25, verbose=False)[0].plot()
        ex.append(np.hstack([cv2.resize(a, (360, 360)), cv2.resize(b, (360, 360))]))
if ex:
    rows = [np.hstack(ex[i:i + 2]) if i + 1 < len(ex) else np.hstack([ex[i], np.full_like(ex[i], 255)]) for i in range(0, len(ex), 2)]
    cv2.imwrite(f'{OUT}/own_examples.jpg', np.vstack(rows))
json.dump({'inventory': inv, 'external': EXT_RES, 'cm': cm.tolist(), 'events': OWN_EV, 'finetune': FT}, open(f'{OUT}/own_results.json', 'w'), indent=1)
mlflow.set_experiment('waste-cv-diploma')
with mlflow.start_run(run_name='OWN_PHOTOS'):
    mlflow.log_metrics({'own_acc_E01': EXT_RES['E01']['top1_acc'], f'own_acc_{BEST}': EXT_RES[BEST]['top1_acc'],
                        'own_acc_E10': FT['acc_after'], 'own_event_F1_kofn': OWN_EV['k_of_n']['F1']})
    mlflow.log_artifacts(OUT, artifact_path='own')
shutil.copy('/content/mlflow.db', f'{ROOT}/mlflow/mlflow.db')
print('=== CELL4_DONE ===')
