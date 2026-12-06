# ===== ДИПЛОМ. Клітинка 1: середовище, дані v0/v1, MLflow, драбина baseline-ів =====
!pip install -q ultralytics mlflow roboflow
import os, glob, json, shutil, yaml, time, collections
from roboflow import Roboflow
from ultralytics import YOLO, settings

from google.colab import drive
drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/Dyplom'   # усі результати й журнал MLflow — на Google Drive
os.makedirs(ROOT, exist_ok=True)
os.environ['MLFLOW_TRACKING_URI'] = f'file://{ROOT}/mlruns'
os.environ['MLFLOW_EXPERIMENT_NAME'] = 'waste-cv-diploma'
settings.update({'mlflow': True})

# ---- дані v0: TACO (Roboflow, 8 класів) — та сама версія, що в курсовій ----
if not os.path.exists('/content/taco/data.yaml'):
    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    rf.workspace("s-workspace-h0zkt").project("taco-trash-data-uvvrh").version(1).download("yolov8", location="/content/taco")
v0 = yaml.safe_load(open('/content/taco/data.yaml'))
NAMES_V0 = v0['names']
print('v0 classes:', NAMES_V0)

# ---- дані v1: гармонізація таксономії TACO -> фракції роздільного збору ----
FRACTIONS = ['plastic', 'film', 'paper', 'glass', 'metal', 'other']
MAP_V0_V1 = {'plastic': 'plastic', 'vinyl': 'film', 'paper': 'paper', 'glass': 'glass',
             'can': 'metal', 'cigarette': 'other', 'food': 'other', 'trash-heap': 'other'}
idx = {i: FRACTIONS.index(MAP_V0_V1[n]) for i, n in enumerate(NAMES_V0)}
for split in ['train', 'valid', 'test']:
    src = f'/content/taco/{split}'
    dst = f'/content/data_v1/{split}'
    os.makedirs(dst + '/labels', exist_ok=True)
    if not os.path.exists(dst + '/images'):
        os.symlink(src + '/images', dst + '/images')
    for f in glob.glob(src + '/labels/*.txt'):
        out = []
        for line in open(f):
            p = line.split()
            if p: out.append(' '.join([str(idx[int(p[0])])] + p[1:]))
        open(dst + '/labels/' + os.path.basename(f), 'w').write('\n'.join(out) + ('\n' if out else ''))
yaml.safe_dump({'path': '/content/data_v1', 'train': 'train/images', 'val': 'valid/images',
                'test': 'test/images', 'names': {i: n for i, n in enumerate(FRACTIONS)}},
               open('/content/data_v1/data.yaml', 'w'), allow_unicode=True)

# ---- EDA: кількість зображень і об'єктів кожного класу у вибірках ----
def stats(root, names):
    res = {}
    for split in ['train', 'valid', 'test']:
        cnt = collections.Counter(); n_img = 0; empty = 0; per_img = []
        for f in glob.glob(f'{root}/{split}/labels/*.txt'):
            n_img += 1; k = 0
            for line in open(f):
                p = line.split()
                if p: cnt[names[int(p[0])]] += 1; k += 1
            empty += (k == 0); per_img.append(k)
        res[split] = dict(images=n_img, empty=empty, objects=sum(cnt.values()),
                          mean_per_img=round(sum(per_img) / max(n_img, 1), 2), per_class=dict(cnt))
    return res
EDA = {'v0': stats('/content/taco', NAMES_V0), 'v1': stats('/content/data_v1', FRACTIONS)}
json.dump(EDA, open(f'{ROOT}/eda_counts.json', 'w'), ensure_ascii=False, indent=1)
print('=== EDA_JSON ==='); print(json.dumps(EDA, ensure_ascii=False)); print('=== END ===')

# ---- драбина baseline-ів (однакове розбиття, seed=0, deterministic) ----
RUNS = [
    # id,   модель,       дані,                           епохи, imgsz
    ('E01', 'yolov8n.pt', '/content/taco/data.yaml',      20,  640),   # відтворення курсової
    ('E02', 'yolov8n.pt', '/content/data_v1/data.yaml',   20,  640),   # лише гармонізація класів
    ('E03', 'yolov8n.pt', '/content/data_v1/data.yaml',   100, 640),   # + довше навчання
    ('E04', 'yolo11n.pt', '/content/data_v1/data.yaml',   100, 640),   # інша архітектура того ж розміру
    ('E05', 'yolov8s.pt', '/content/data_v1/data.yaml',   100, 640),   # більша модель
]
LOG = f'{ROOT}/experiments.jsonl'
done = {json.loads(l)['id'] for l in open(LOG)} if os.path.exists(LOG) else set()
for rid, w, data, ep, sz in RUNS:
    if rid in done: continue
    t0 = time.time()
    m = YOLO(w)
    m.train(data=data, epochs=ep, imgsz=sz, batch=16, patience=20, seed=0, deterministic=True,
            cache='ram', project=f'{ROOT}/runs', name=rid, exist_ok=True, verbose=False, plots=True)
    best = YOLO(f'{ROOT}/runs/{rid}/weights/best.pt')
    r = best.val(data=data, split='val', imgsz=sz, batch=16, plots=True, verbose=False,
                 project=f'{ROOT}/runs', name=rid + '_val', exist_ok=True)
    rec = dict(id=rid, model=w, data=os.path.basename(os.path.dirname(data)), epochs_max=ep, imgsz=sz,
               P=round(float(r.box.mp), 4), R=round(float(r.box.mr), 4),
               mAP50=round(float(r.box.map50), 4), mAP50_95=round(float(r.box.map), 4),
               per_class_mAP50={best.names[int(c)]: round(float(r.box.ap50[i]), 4) for i, c in enumerate(r.box.ap_class_index)},
               train_min=round((time.time() - t0) / 60, 1),
               speed_ms=r.speed, params_M=round(sum(p.numel() for p in best.model.parameters()) / 1e6, 2))
    open(LOG, 'a').write(json.dumps(rec, ensure_ascii=False) + '\n')
    print('=== RUN ===', json.dumps(rec, ensure_ascii=False))
print('=== ALL_RUNS ==='); print(open(LOG).read()); print('=== END ===')
