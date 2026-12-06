# ===== Cell 9: evaluation within the operating domain (secondary analysis, declared after the main test):
# COCO-style size ranges rescaled to a 640-px input: medium+large = object area >= (32/640)^2 of the image,
# large = >= (96/640)^2. GT outside the range is "ignored": matched predictions are not counted as FP,
# unmatched predictions outside the range are dropped. Variant B also excludes the fraction "other".
import json, numpy as np, cv2
OUT = '/content/drive/MyDrive/Dyplom/eval'
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float))
SIZES = {}
for p in TEST_IMGS:
    h, w = cv2.imread(p).shape[:2]; SIZES[p] = h * w
def barea(b): return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
def match_scope(preds, gts, A, amin, classes, thr=0.5):
    res, ngt = [], np.zeros(len(FR), int)
    for c in classes:
        g = [x[1:] for x in gts if x[0] == c]; ign = [barea(b) / A < amin for b in g]
        ngt[c] = sum(1 for i in ign if not i); used = [False] * len(g)
        for s, box in sorted([(p[1], p[2]) for p in preds if p[0] == c], reverse=True):
            best, bj = thr, -1
            for j, gb in enumerate(g):
                if not used[j]:
                    v = iou(box, gb)
                    if v >= best: best, bj = v, j
            if bj >= 0:
                used[bj] = True
                if not ign[bj]: res.append((c, s, 1))          # TP on an in-scope object
            elif barea(box) / A >= amin: res.append((c, s, 0))  # FP only if the prediction itself is in scope
    return res, ngt
def scope_metrics(per, idx, classes):
    cl, cf, tp, ngt = [], [], [], np.zeros(len(FR), int)
    for i in idx:
        r, n = per[i]; ngt += n
        for c, s, t in r: cl.append(c); cf.append(s); tp.append(t)
    cl, cf, tp = np.array(cl, int), np.array(cf), np.array(tp)
    aps = [ap101(cf[cl == c], tp[cl == c], ngt[c]) for c in classes]
    return float(np.nanmean(aps)), dict(zip([FR[c] for c in classes], aps)), int(ngt.sum())
RES = {}
for scope, amin in (('all', 0.0), ('medium+large', (32 / 640) ** 2), ('large', (96 / 640) ** 2)):
    for variant, classes in (('6 fractions', list(range(6))), ('without other', [0, 1, 2, 3, 4])):
        per = {rid: [match_scope(pr, g, SIZES[p], amin, classes) for pr, g, p in zip(M[rid].preds, TEST_GT, TEST_IMGS)] for rid in M}
        rng = np.random.default_rng(0); n = len(TEST_IMGS); B = []
        for _ in range(1000):
            idx = rng.integers(0, n, n); B.append({rid: scope_metrics(per[rid], idx, classes)[0] for rid in per})
        row = {}
        for rid in per:
            m, ap, ng = scope_metrics(per[rid], range(n), classes)
            row[rid] = {'mAP50': round(m, 4), 'ci95': [round(float(np.percentile([b[rid] for b in B], q)), 4) for q in (2.5, 97.5)], 'n_gt': ng}
        for rid in ('E05', 'E07', 'E09'):
            d = np.array([b[rid] - b['E01'] for b in B])
            row[f'{rid}-E01'] = {'diff': round(row[rid]['mAP50'] - row['E01']['mAP50'], 4),
                                 'ci95': [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]}
        RES[f'{scope} | {variant}'] = row
        emit('SCOPE', {'scope': scope, 'variant': variant, 'n_gt': row['E01']['n_gt'],
                       **{k: (v['mAP50'] if 'mAP50' in v else v) for k, v in row.items()}})
json.dump(RES, open(f'{OUT}/scope_eval.json', 'w'), indent=1)
print('=== CELL9_DONE ===')
