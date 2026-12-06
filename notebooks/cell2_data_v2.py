# ===== ДИПЛОМ. Клітинка 2: дані v2 (TACO + TrashNet з автоматичною розміткою), балансування, imgsz =====
import os, glob, json, random, shutil, zipfile, time, yaml, collections, urllib.request
import numpy as np, cv2
from ultralytics import YOLO, YOLOWorld
ROOT = '/content/drive/MyDrive/Dyplom'
FRACTIONS = ['plastic', 'film', 'paper', 'glass', 'metal', 'other']
random.seed(0); np.random.seed(0)

# ---- 1. TrashNet: завантаження ----
if not os.path.exists('/content/trashnet/dataset-resized'):
    os.makedirs('/content/trashnet', exist_ok=True)
    urllib.request.urlretrieve('https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip', '/content/trashnet/ds.zip')
    zipfile.ZipFile('/content/trashnet/ds.zip').extractall('/content/trashnet')
TN_MAP = {'cardboard': 'paper', 'paper': 'paper', 'glass': 'glass', 'metal': 'metal', 'plastic': 'plastic', 'trash': 'other'}

# ---- 2. Напівавтоматична розмітка: YOLO-World (відкритий словник) + резервний поріг по білому фону ----
world = YOLOWorld('yolov8s-worldv2.pt')
world.set_classes(['bottle', 'can', 'box', 'paper', 'glass jar', 'plastic bag', 'trash'])
def box_threshold(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ys, xs = np.where(m > 0)
    if len(xs) < 50: return None
    return xs.min(), ys.min(), xs.max(), ys.max()
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0
items = []
for cls_dir in sorted(glob.glob('/content/trashnet/dataset-resized/*')):
    c = os.path.basename(cls_dir)
    for f in sorted(glob.glob(cls_dir + '/*.jpg')): items.append((f, TN_MAP[c], c))
random.shuffle(items)
by_cls = collections.defaultdict(list)
for it in items: by_cls[it[2]].append(it)
split_of = {}
for c, lst in by_cls.items():            # стратифіковане розбиття 70/15/15 за вихідним класом TrashNet
    n = len(lst); a, b = int(.7 * n), int(.85 * n)
    for i, it in enumerate(lst): split_of[it[0]] = 'train' if i < a else ('valid' if i < b else 'test')
label_stats = collections.Counter(); ious = []
for f, frac, c in items:
    sp = split_of[f]
    out_i = f'/content/trashnet_yolo/{sp}/images'; out_l = f'/content/trashnet_yolo/{sp}/labels'
    os.makedirs(out_i, exist_ok=True); os.makedirs(out_l, exist_ok=True)
    img = cv2.imread(f); h, w = img.shape[:2]
    r = world.predict(img, conf=0.05, verbose=False)[0]
    bw = None
    if len(r.boxes):
        k = int(np.argmax((r.boxes.xyxy[:, 2] - r.boxes.xyxy[:, 0]).cpu() * (r.boxes.xyxy[:, 3] - r.boxes.xyxy[:, 1]).cpu()))
        bw = r.boxes.xyxy[k].cpu().numpy().tolist()
    bt = box_threshold(img)
    if bw is not None and bt is not None: ious.append(iou(bw, bt))
    box = bw if bw is not None else bt
    label_stats['world' if bw is not None else ('threshold' if bt is not None else 'none')] += 1
    if box is None: continue
    x1, y1, x2, y2 = box
    name = 'tn_' + c + '_' + os.path.basename(f)
    shutil.copy(f, f'{out_i}/{name}')
    open(f'{out_l}/{name[:-4]}.txt', 'w').write(f'{FRACTIONS.index(frac)} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n')
AUTOLABEL = dict(sources=dict(label_stats), iou_world_vs_threshold_mean=round(float(np.mean(ious)), 3),
                 iou_ge_05_share=round(float(np.mean(np.array(ious) >= 0.5)), 3), n_pairs=len(ious))
json.dump(AUTOLABEL, open(f'{ROOT}/autolabel_trashnet.json', 'w'), indent=1)
print('=== AUTOLABEL ===', json.dumps(AUTOLABEL))

# ---- 3. Дані v2 = TACO(v1) + TrashNet; списки зображень; oversampling рідкісних класів ----
def img_list(root, split): return sorted(glob.glob(f'{root}/{split}/images/*'))
def lbl_of(p): return p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
def classes_in(p):
    try: return {int(l.split()[0]) for l in open(lbl_of(p)) if l.strip()}
    except FileNotFoundError: return set()
os.makedirs('/content/data_v2', exist_ok=True)
tr_v1 = img_list('/content/data_v1', 'train'); tr_tn = img_list('/content/trashnet_yolo', 'train')
RARE = {FRACTIONS.index('glass'), FRACTIONS.index('metal')}
def oversample(lst, k=3): return lst + [p for p in lst if classes_in(p) & RARE] * (k - 1)
lists = {
    'v1os_train': oversample(tr_v1),
    'v2_train': tr_v1 + tr_tn,
    'v2os_train': oversample(tr_v1 + tr_tn),
    'v2_val': img_list('/content/data_v1', 'valid') + img_list('/content/trashnet_yolo', 'valid'),
}
for k, v in lists.items(): open(f'/content/data_v2/{k}.txt', 'w').write('\n'.join(v) + '\n')
def mk_yaml(name, train):
    y = {'train': f'/content/data_v2/{train}.txt', 'val': '/content/data_v1/valid/images',   # відбір моделей — на валідації TACO (цільовий домен)
         'test': '/content/data_v1/test/images', 'names': {i: n for i, n in enumerate(FRACTIONS)}}
    yaml.safe_dump(y, open(f'/content/data_v2/{name}.yaml', 'w')); return f'/content/data_v2/{name}.yaml'
Y = {'v1os': mk_yaml('v1os', 'v1os_train'), 'v2': mk_yaml('v2', 'v2_train'), 'v2os': mk_yaml('v2os', 'v2os_train')}
cnt = {k: collections.Counter(FRACTIONS[c] for p in v for c in [int(l.split()[0]) for l in open(lbl_of(p)) if l.strip()]) for k, v in lists.items()}
json.dump({k: dict(v) for k, v in cnt.items()}, open(f'{ROOT}/eda_counts_v2.json', 'w'), indent=1)
print('=== V2_COUNTS ===', json.dumps({k: dict(v) for k, v in cnt.items()}))

# ---- 4. Експерименти E06–E09 (з відновленням після відключення) ----
RUNS2 = [
    ('E06', 'yolov8n.pt', Y['v1os'], 100, 640),   # + балансування рідкісних класів
    ('E07', 'yolov8n.pt', Y['v2'],   100, 640),   # + об'єднання з TrashNet
    ('E08', 'yolov8n.pt', Y['v2os'], 100, 640),   # + об'єднання + балансування
    ('E09', 'yolov8n.pt', Y['v2os'], 100, 960),   # + більший вхід для дрібних об'єктів
]
LOG = f'{ROOT}/experiments.jsonl'
done = {json.loads(l)['id'] for l in open(LOG)} if os.path.exists(LOG) else set()
for rid, w, data, ep, sz in RUNS2:
    if rid in done: continue
    t0 = time.time(); last = f'{ROOT}/runs/{rid}/weights/last.pt'
    if os.path.exists(last):
        try: YOLO(last).train(resume=True)
        except AssertionError as e: print(rid, 'resume skipped:', e)
    else:
        YOLO(w).train(data=data, epochs=ep, imgsz=sz, batch=16 if sz <= 640 else 8, patience=20, seed=0,
                      deterministic=True, cache='ram', project=f'{ROOT}/runs', name=rid, exist_ok=True,
                      verbose=False, plots=True, save_period=10)
    best = YOLO(f'{ROOT}/runs/{rid}/weights/best.pt')
    r = best.val(data='/content/data_v1/data.yaml', split='val', imgsz=sz, batch=16, plots=True, verbose=False,
                 project=f'{ROOT}/runs', name=rid + '_val', exist_ok=True)
    rec = dict(id=rid, model=w, data=os.path.basename(data), epochs_max=ep, imgsz=sz,
               P=round(float(r.box.mp), 4), R=round(float(r.box.mr), 4),
               mAP50=round(float(r.box.map50), 4), mAP50_95=round(float(r.box.map), 4),
               per_class_mAP50={best.names[int(c)]: round(float(r.box.ap50[i]), 4) for i, c in enumerate(r.box.ap_class_index)},
               train_min=round((time.time() - t0) / 60, 1), speed_ms=r.speed,
               params_M=round(sum(p.numel() for p in best.model.parameters()) / 1e6, 2))
    open(LOG, 'a').write(json.dumps(rec, ensure_ascii=False) + '\n')
    print('=== RUN ===', json.dumps(rec, ensure_ascii=False))
print('=== ALL_RUNS ==='); print(open(LOG).read()); print('=== END ===')
