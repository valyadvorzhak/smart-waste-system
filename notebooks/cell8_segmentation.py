# ===== Cell 8: segmentation for the litter-area measure L(R) (formula 2.11) on the ORIGINAL TACO masks:
# YOLOv8n-seg (trained, class-agnostic "waste") vs zero-shot FastSAM / MobileSAM prompted with boxes
import os, json, glob, random, time, shutil, subprocess
import numpy as np, cv2, requests
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO, FastSAM, SAM
os.chdir('/content')
ROOT = '/content/drive/MyDrive/Dyplom'; OUT = f'{ROOT}/eval/seg'; os.makedirs(OUT, exist_ok=True)
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float))
if not os.path.exists('/content/TACO'):
    subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/pedropro/TACO', '/content/TACO'], check=True)
coco = json.load(open('/content/TACO/data/annotations.json'))
imgs = {im['id']: im for im in coco['images']}
anns = {}
for a in coco['annotations']: anns.setdefault(a['image_id'], []).append(a)
emit('TACO_ORIG', {'images': len(imgs), 'annotations': len(coco['annotations'])})

# ---- download and downscale (long side 1024) ----
SRC = '/content/taco_orig'; os.makedirs(SRC, exist_ok=True)
def fetch(im):
    dst = f"{SRC}/{im['id']}.jpg"
    if os.path.exists(dst): return im['id'], True
    for url in (im.get('flickr_640_url'), im.get('flickr_url')):
        if not url: continue
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200 and len(r.content) > 1000:
                a = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
                if a is None: continue
                s = 1024 / max(a.shape[:2])
                if s < 1: a = cv2.resize(a, (int(a.shape[1] * s), int(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(dst, a, [cv2.IMWRITE_JPEG_QUALITY, 92]); return im['id'], True
        except Exception: pass
    return im['id'], False
with ThreadPoolExecutor(24) as ex: got = list(ex.map(fetch, imgs.values()))
ok_ids = sorted(i for i, ok in got if ok)
emit('DOWNLOADED', {'ok': len(ok_ids), 'failed': len(got) - len(ok_ids)})

def gt_mask(iid, shape):
    """Union and per-object masks at the downscaled resolution."""
    im = imgs[iid]; sx, sy = shape[1] / im['width'], shape[0] / im['height']; objs = []
    for a in anns.get(iid, []):
        m = np.zeros(shape[:2], np.uint8)
        for poly in a['segmentation'] if isinstance(a['segmentation'], list) else []:
            pts = np.array(poly, np.float32).reshape(-1, 2) * [sx, sy]
            cv2.fillPoly(m, [pts.astype(np.int32)], 1)
        x, y, w, h = a['bbox']; objs.append((m, [x * sx, y * sy, (x + w) * sx, (y + h) * sy]))
    return objs

# ---- YOLO-seg dataset (single class), split 80/20 by image ----
random.Random(0).shuffle(ok_ids); n_te = len(ok_ids) // 5; TE, TR = ok_ids[:n_te], ok_ids[n_te:]
D = '/content/taco_seg'
for sp, ids in (('train', TR), ('val', TE)):
    os.makedirs(f'{D}/{sp}/images', exist_ok=True); os.makedirs(f'{D}/{sp}/labels', exist_ok=True)
    for iid in ids:
        a = cv2.imread(f'{SRC}/{iid}.jpg'); h, w = a.shape[:2]; im = imgs[iid]; sx, sy = w / im['width'], h / im['height']
        shutil.copy(f'{SRC}/{iid}.jpg', f'{D}/{sp}/images/{iid}.jpg')
        with open(f'{D}/{sp}/labels/{iid}.txt', 'w') as f:
            for an in anns.get(iid, []):
                for poly in an['segmentation'] if isinstance(an['segmentation'], list) else []:
                    pts = np.array(poly, np.float32).reshape(-1, 2) * [sx / w, sy / h]
                    if len(pts) >= 3: f.write('0 ' + ' '.join(f'{v:.5f}' for v in np.clip(pts, 0, 1).ravel()) + '\n')
open(f'{D}/data.yaml', 'w').write(f'path: {D}\ntrain: train/images\nval: val/images\nnames:\n  0: waste\n')
emit('SEG_SPLIT', {'train': len(TR), 'test': len(TE)})
rid = 'S01'
if not os.path.exists(f'{ROOT}/runs/{rid}/weights/best.pt'):
    YOLO('yolov8n-seg.pt').train(data=f'{D}/data.yaml', epochs=60, imgsz=640, batch=16, patience=15, seed=0, deterministic=True,
                                 project=f'{ROOT}/runs', name=rid, exist_ok=True, verbose=False, plots=True, save_period=10)
seg = YOLO(f'{ROOT}/runs/{rid}/weights/best.pt')
v = seg.val(data=f'{D}/data.yaml', split='val', imgsz=640, verbose=False, plots=False, project=f'{ROOT}/runs', name=rid + '_val', exist_ok=True)
SEGVAL = {'box_mAP50': round(float(v.box.map50), 4), 'mask_mAP50': round(float(v.seg.map50), 4), 'mask_mAP50_95': round(float(v.seg.map), 4)}
emit('SEG_VAL', SEGVAL)

# ---- per-object mask quality with GT-box prompts (pure segmentation quality) + litter-area error ----
fsam = FastSAM('FastSAM-s.pt'); msam = SAM('mobile_sam.pt')
def miou(a, b):
    u = np.logical_or(a, b).sum(); return np.logical_and(a, b).sum() / u if u else 0.0
def prompt_masks(model, im, boxes):
    if not boxes: return []
    r = model(im, bboxes=boxes, verbose=False, retina_masks=True)[0] if model is fsam else model(im, bboxes=boxes, verbose=False)[0]
    if r.masks is None: return [np.zeros(im.shape[:2], bool) for _ in boxes]
    ms = r.masks.data.cpu().numpy() > 0.5
    ms = [cv2.resize(m.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool) for m in ms]
    return ms
obj_iou = {'box': [], 'fastsam': [], 'mobilesam': []}; cover = []
area = {'gt': [], 'box': [], 'fastsam': [], 'mobilesam': [], 'yoloseg': []}
times = {'fastsam': [], 'mobilesam': [], 'yoloseg': []}
for iid in TE:
    im = cv2.imread(f'{SRC}/{iid}.jpg'); H, Wd = im.shape[:2]; objs = gt_mask(iid, im.shape)
    if not objs: continue
    gtu = np.zeros((H, Wd), bool)
    for m, _ in objs: gtu |= m.astype(bool)
    gboxes = [b for _, b in objs]
    # (a) GT boxes as prompts: object-level mask IoU
    for name, model in (('fastsam', fsam), ('mobilesam', msam)):
        t0 = time.time(); ms = prompt_masks(model, im, gboxes); times[name].append(time.time() - t0)
        for (g, b), pm in zip(objs, ms + [np.zeros((H, Wd), bool)] * (len(objs) - len(ms))):
            obj_iou[name].append(miou(g.astype(bool), pm))
    for g, b in objs:
        bm = np.zeros((H, Wd), bool); x1, y1, x2, y2 = map(int, b); bm[y1:y2, x1:x2] = True
        obj_iou['box'].append(miou(g.astype(bool), bm))
    # (b) fully automatic pipeline: YOLO-seg masks; its boxes as prompts for zero-shot models
    t0 = time.time(); r = seg.predict(im, conf=0.25, imgsz=640, verbose=False, retina_masks=True)[0]; times['yoloseg'].append(time.time() - t0)
    pu = np.zeros((H, Wd), bool); bu = np.zeros((H, Wd), bool); pboxes = r.boxes.xyxy.cpu().numpy().tolist() if len(r.boxes) else []
    if r.masks is not None:
        for m in r.masks.data.cpu().numpy(): pu |= cv2.resize(m, (Wd, H)) > 0.5
    for b in pboxes:
        x1, y1, x2, y2 = map(int, b); bu[y1:y2, x1:x2] = True
    for g, _ in objs:  # share of each GT object's pixels covered by the automatic YOLO-seg masks
        if g.any(): cover.append((pu & g.astype(bool)).sum() / g.sum())
    area['gt'].append(gtu.mean()); area['yoloseg'].append(pu.mean()); area['box'].append(bu.mean())
    for name, model in (('fastsam', fsam), ('mobilesam', msam)):
        u = np.zeros((H, Wd), bool)
        for pm in prompt_masks(model, im, pboxes): u |= pm
        area[name].append(u.mean())
from scipy.stats import spearmanr
gt = np.array(area['gt'])
SEGRES = {'objects': len(obj_iou['box']), 'images': len(gt),
          'object_mask_iou_gt_prompts': {k: round(float(np.mean(v)), 3) for k, v in obj_iou.items() if v},
          'yoloseg_object_coverage': round(float(np.mean(cover)), 3), 'yoloseg_objects_found_50pct': round(float(np.mean(np.array(cover) >= .5)), 3),
          'litter_area': {k: {'MAE_pp': round(float(np.mean(np.abs(np.array(v) - gt))) * 100, 2),
                              'bias_pp': round(float(np.mean(np.array(v) - gt)) * 100, 2),
                              'spearman': round(float(spearmanr(v, gt).correlation), 3)} for k, v in area.items() if k != 'gt'},
          'mean_gt_area_pct': round(float(gt.mean()) * 100, 2),
          'gpu_ms_per_image': {k: round(float(np.median(v)) * 1000, 1) for k, v in times.items()}, 'yoloseg_val': SEGVAL}
emit('SEG_RESULTS', SEGRES)
json.dump(SEGRES, open(f'{OUT}/seg_results.json', 'w'), indent=1)
# ---- figure: 3 test images, GT / YOLO-seg / FastSAM / MobileSAM ----
rows = []
for iid in TE[:40]:
    im = cv2.imread(f'{SRC}/{iid}.jpg'); objs = gt_mask(iid, im.shape)
    if len(objs) < 2: continue
    H, Wd = im.shape[:2]; r = seg.predict(im, conf=0.25, imgsz=640, verbose=False, retina_masks=True)[0]
    pboxes = r.boxes.xyxy.cpu().numpy().tolist() if len(r.boxes) else []
    def over(mask, color):
        o = im.copy(); o[mask] = (0.45 * o[mask] + 0.55 * np.array(color)).astype(np.uint8); return cv2.resize(o, (360, int(360 * H / Wd)))
    g = np.zeros((H, Wd), bool)
    for m, _ in objs: g |= m.astype(bool)
    yu = np.zeros((H, Wd), bool)
    if r.masks is not None:
        for m in r.masks.data.cpu().numpy(): yu |= cv2.resize(m, (Wd, H)) > 0.5
    fu = np.zeros((H, Wd), bool); mu = np.zeros((H, Wd), bool)
    for pm in prompt_masks(fsam, im, pboxes): fu |= pm
    for pm in prompt_masks(msam, im, pboxes): mu |= pm
    rows.append(np.hstack([over(g, (0, 200, 0)), over(yu, (0, 0, 255)), over(fu, (255, 0, 0)), over(mu, (0, 160, 255))]))
    if len(rows) == 3: break
h = min(r.shape[0] for r in rows); rows = [r[:h] for r in rows]
cv2.imwrite(f'{OUT}/seg_examples.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
print('=== CELL8_DONE ===')
