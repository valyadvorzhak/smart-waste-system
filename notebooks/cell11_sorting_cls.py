# ===== Cell 11: Study 3 (pre-registered 6.12.2026 15:15): sorting-station scenario, per-item fraction classification
# YOLOv8n-cls on TrashNet (same stratified 70/15/15 split), 5 fractions (TrashNet has no film).
# Criteria: accuracy >= 0.85 on the TrashNet test; accuracy >= 0.70 on own photos (independent test, 5 fractions).
import os, glob, json, shutil
import numpy as np, cv2, mlflow
from ultralytics import YOLO
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir('/content')
ROOT = '/content/drive/MyDrive/Dyplom'; OUT = f'{ROOT}/eval/study3'; os.makedirs(OUT, exist_ok=True)
PH = '/content/drive/MyDrive/Dyplom_photos'
FR = ['plastic', 'film', 'paper', 'glass', 'metal', 'other']; F5 = ['plastic', 'paper', 'glass', 'metal', 'other']
UA = {'plastic': 'пластик', 'paper': 'папір', 'glass': 'скло', 'metal': 'метал', 'other': 'інше', 'film': 'плівка'}
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float))
assert os.path.isdir('/content/trashnet_yolo/train/labels'), 'run cell 2 first (trashnet_yolo)'
D = '/content/cls_trashnet'
if not os.path.isdir(f'{D}/train'):
    for sp, dst in (('train', 'train'), ('valid', 'val'), ('test', 'test')):
        for lf in glob.glob(f'/content/trashnet_yolo/{sp}/labels/*.txt'):
            c = FR[int(open(lf).read().split()[0])]; img = lf.replace('/labels/', '/images/').replace('.txt', '.jpg')
            os.makedirs(f'{D}/{dst}/{c}', exist_ok=True); shutil.copy(img, f'{D}/{dst}/{c}/')
emit('CLS_DATA', {sp: {c: len(os.listdir(f'{D}/{sp}/{c}')) for c in sorted(os.listdir(f'{D}/{sp}'))} for sp in ('train', 'val', 'test')})
rid = 'S3A'
if not os.path.exists(f'{ROOT}/runs/{rid}/weights/best.pt'):
    YOLO('yolov8n-cls.pt').train(data=D, epochs=30, imgsz=224, batch=64, seed=0, deterministic=True,
                                 project=f'{ROOT}/runs', name=rid, exist_ok=True, verbose=False, plots=True)
m = YOLO(f'{ROOT}/runs/{rid}/weights/best.pt'); names = [m.names[i] for i in range(len(m.names))]
def classify(paths):
    out = []
    for i in range(0, len(paths), 64):
        out += [names[int(r.probs.top1)] for r in m.predict(paths[i:i + 64], imgsz=224, verbose=False)]
    return out
def report(tag, paths, truth, groups=None, B=1000):
    pred = classify(paths); truth = np.array(truth); pred = np.array(pred)
    acc = float((pred == truth).mean())
    labels = [c for c in F5 if c in set(truth) | set(pred)]
    cm = np.array([[int(((truth == a) & (pred == b)).sum()) for b in labels] for a in labels])
    f1s = []
    for k, c in enumerate(labels):
        tp = cm[k, k]; p = tp / max(cm[:, k].sum(), 1); r = tp / max(cm[k, :].sum(), 1); f1s.append(2 * p * r / max(p + r, 1e-9))
    rng = np.random.default_rng(0); n = len(truth)
    if groups is None: groups = list(range(n))
    ug = sorted(set(groups)); gi = {g: [i for i, x in enumerate(groups) if x == g] for g in ug}
    bs = [float(np.mean([pred[i] == truth[i] for g in rng.choice(ug, len(ug)) for i in gi[g]])) for _ in range(B)]
    res = {'n': n, 'groups': len(ug), 'accuracy': round(acc, 4), 'acc_ci95': [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)],
           'macro_F1': round(float(np.mean(f1s)), 4), 'per_class_recall': {c: round(cm[k, k] / max(cm[k, :].sum(), 1), 3) for k, c in enumerate(labels)},
           'labels': labels, 'cm': cm.tolist()}
    emit(tag, res)
    fig, ax = plt.subplots(figsize=(4.8, 4.2)); rs = cm.sum(1, keepdims=True); nm = np.divide(cm, rs, out=np.zeros(cm.shape), where=rs > 0)
    ax.imshow(nm, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]: ax.text(j, i, f'{cm[i, j]}\n{nm[i, j]:.2f}', ha='center', va='center', fontsize=8, color='white' if nm[i, j] > .55 else 'black')
    ax.set_xticks(range(len(labels))); ax.set_xticklabels([UA[c] for c in labels], rotation=45, ha='right')
    ax.set_yticks(range(len(labels))); ax.set_yticklabels([UA[c] for c in labels]); ax.set_xlabel('Прогноз'); ax.set_ylabel('Істинна фракція')
    fig.tight_layout(); fig.savefig(f'{OUT}/cm_{tag}.png', dpi=200); plt.close(fig)
    return res, pred
R = {}
tp_ = sorted(glob.glob(f'{D}/test/*/*')); R['trashnet_test'], _ = report('TRASHNET_TEST', tp_, [p.split('/')[-2] for p in tp_])
R['trashnet_test']['criterion_0.85_met'] = R['trashnet_test']['accuracy'] >= 0.85
# own photos: class folders, optional per-item subfolders (grouped bootstrap by item)
EXT = ('.jpg', '.jpeg', '.png', '.webp'); own, truth, grp, film = [], [], [], []
for c in FR:
    for p in sorted(glob.glob(f'{PH}/{c}/**/*', recursive=True)):
        if not p.lower().endswith(EXT): continue
        rel = os.path.relpath(p, f'{PH}/{c}'); g = f'{c}/' + (rel.split('/')[0] if '/' in rel else os.path.basename(p))
        if c == 'film': film.append(p); continue
        own.append(p); truth.append(c); grp.append(g)
if own:
    R['own_photos'], _ = report('OWN_PHOTOS', own, truth, grp)
    R['own_photos']['criterion_0.70_met'] = R['own_photos']['accuracy'] >= 0.70
    R['own_photos']['classes_present'] = sorted(set(truth))
if film:
    fp = classify(film); R['own_film_predicted_as'] = {c: int(sum(1 for x in fp if x == c)) for c in F5}; emit('OWN_FILM', R['own_film_predicted_as'])
json.dump(R, open(f'{OUT}/study3.json', 'w'), indent=1)
(os.path.exists('/content/mlflow.db') or not os.path.exists(f'{ROOT}/mlflow/mlflow.db') or shutil.copy(f'{ROOT}/mlflow/mlflow.db', '/content/mlflow.db'))
mlflow.set_tracking_uri('sqlite:////content/mlflow.db'); mlflow.set_experiment('waste-cv-diploma')
with mlflow.start_run(run_name='STUDY3_sorting_cls'):
    mlflow.log_metric('trashnet_test_acc', R['trashnet_test']['accuracy'])
    if 'own_photos' in R: mlflow.log_metric('own_acc', R['own_photos']['accuracy'])
os.makedirs(f'{ROOT}/mlflow', exist_ok=True); shutil.copy('/content/mlflow.db', f'{ROOT}/mlflow/mlflow.db')
print('=== CELL11_DONE ===')
