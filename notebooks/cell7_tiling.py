# ===== Cell 7: sliced (tiled) inference against small-object misses. Declared AFTER the primary test
# evaluation: tiling parameters are chosen on VALIDATION only; the test result is reported as post-hoc.
import json, time, numpy as np, cv2, torch, torchvision
from ultralytics import YOLO
OUT = '/content/drive/MyDrive/Dyplom/eval'
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float))
shapes = [cv2.imread(p).shape[:2] for p in VAL_IMGS[:20]]
emit('IMG_SHAPES', {'val_first20': sorted(set(shapes))})

def tiled_predict(rid, imgs, grid, overlap=0.2, conf=0.001, full=True, nms_iou=0.6):
    m = YOLO(W(rid)); sz = RUN[rid]['imgsz']; out = []
    for p in imgs:
        im = cv2.imread(p); H, Wd = im.shape[:2]; crops, offs = [], []
        if full: crops.append(im); offs.append((0, 0, 1.0))
        if grid > 1:
            tw, th = int(Wd / (grid - (grid - 1) * overlap)), int(H / (grid - (grid - 1) * overlap))
            xs = np.linspace(0, Wd - tw, grid).astype(int); ys = np.linspace(0, H - th, grid).astype(int)
            for y in ys:
                for x in xs:
                    crops.append(im[y:y + th, x:x + tw]); offs.append((x, y, 1.0))
        res = m.predict(crops, conf=conf, imgsz=sz, verbose=False, max_det=300)
        B, S, C = [], [], []
        for r, (ox, oy, _) in zip(res, offs):
            b = r.boxes
            if len(b) == 0: continue
            xy = b.xyxy.cpu().clone(); xy[:, [0, 2]] += ox; xy[:, [1, 3]] += oy
            B.append(xy); S.append(b.conf.cpu()); C.append(torch.tensor([FR.index(PHI[m.names[int(c)]]) for c in b.cls.tolist()]))
        if not B: out.append([]); continue
        B, S, C = torch.cat(B), torch.cat(S), torch.cat(C)
        keep = torchvision.ops.batched_nms(B, S, C, nms_iou)[:300]
        out.append([(int(C[k]), float(S[k]), tuple(map(float, B[k]))) for k in keep])
    return out

# ---- choose model x grid on VALIDATION ----
VALRES = []
for rid in ['E07', 'E05', 'E09']:
    for grid in [1, 2, 3]:
        t0 = time.time(); pv = tiled_predict(rid, VAL_IMGS, grid, full=True); dt = (time.time() - t0) / len(VAL_IMGS)
        met = Matched(pv, VAL_GT).metrics()
        VALRES.append({'model': rid, 'grid': grid, 'n_crops': 1 + (grid * grid if grid > 1 else 0), 'val_mAP50': round(met['mAP50'], 4),
                       'val_R': round(met['R'], 3), 'val_P': round(met['P'], 3), 'gpu_s_per_img': round(dt, 3)})
        emit('TILE_VAL', VALRES[-1])
best = max(VALRES, key=lambda r: r['val_mAP50'])
emit('TILE_CHOSEN', best)
# ---- one post-hoc evaluation on TEST of the chosen configuration ----
pt = tiled_predict(best['model'], TEST_IMGS, best['grid'], full=True)
MT = Matched(pt, TEST_GT)
rng = np.random.default_rng(0); n = len(TEST_IMGS); vals = []
for _ in range(1000):
    idx = rng.integers(0, n, n)
    vals.append((MT.metrics(idx)['mAP50'], M['E01'].metrics(idx)['mAP50'], M[best['model']].metrics(idx)['mAP50']))
vals = np.array(vals); met = MT.metrics()
TT = {'config': best, 'test_mAP50': round(met['mAP50'], 4), 'test_ci95': [round(float(np.percentile(vals[:, 0], q)), 4) for q in (2.5, 97.5)],
      'P': round(met['P'], 3), 'R': round(met['R'], 3), 'AP50': {k: (None if np.isnan(v) else round(v, 4)) for k, v in met['AP50'].items()},
      'diff_vs_E01': round(float(met['mAP50'] - TEST['E01']['mAP50']), 4),
      'diff_vs_E01_ci95': [round(float(np.percentile(vals[:, 0] - vals[:, 1], q)), 4) for q in (2.5, 97.5)],
      'diff_vs_same_model_no_tiles_ci95': [round(float(np.percentile(vals[:, 0] - vals[:, 2], q)), 4) for q in (2.5, 97.5)]}
cm = confusion(MT); K = len(FR)
TT['missed'] = int(cm[:K, K].sum()); TT['correct'] = int(np.trace(cm[:K, :K])); TT['fp_bg'] = int(cm[K, :K].sum())
emit('TILE_TEST', TT)
json.dump({'val': VALRES, 'test': TT}, open(f'{OUT}/tiling.json', 'w'), indent=1)
print('=== CELL7_DONE ===')
