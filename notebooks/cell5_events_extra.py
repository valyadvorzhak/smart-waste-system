# ===== Cell 5: event-level analysis at matched recall (secondary, declared after the primary criterion
# P>=0.80 turned out to be reachable only at extreme thresholds), PR fronts on test, MLflow logging =====
import json, os, shutil, numpy as np, mlflow
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
mlflow.set_tracking_uri('sqlite:////content/mlflow.db')   # Ultralytics callback overrides the env variable
OUT = '/content/drive/MyDrive/Dyplom/eval'
def emit(tag, obj): print(f'=== {tag} ===', json.dumps(obj, ensure_ascii=False, default=float))
TESTTAB = [{'rule': ru, 'tau': round(t, 2), 'rho': r, **event_metrics(EV_TEST, ru, t, r)} for ru, t, r in grid]
json.dump(TESTTAB, open(f'{OUT}/events_test_grid.json', 'w'))
RES = {}
for r0 in (0.4, 0.5, 0.6):
    pick = {}
    for ru in ('single', 'first_hit', 'k_of_n'):
        rows = [x for x in VALTAB if x['rule'] == ru and x['R'] >= r0]
        pick[ru] = max(rows, key=lambda x: (x['P'], x['R'])) if rows else None
    rng = np.random.default_rng(0); n = len(EV_TEST); B = 1000
    bs = {ru: [] for ru in pick if pick[ru]}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        for ru in bs: bs[ru].append(event_metrics(EV_TEST, ru, pick[ru]['tau'], pick[ru]['rho'], idx))
    out = {}
    for ru in bs:
        c = pick[ru]; m = event_metrics(EV_TEST, ru, c['tau'], c['rho'])
        out[ru] = {'tau': c['tau'], 'rho': c['rho'], 'val_P': round(c['P'], 3), 'val_R': round(c['R'], 3),
                   **{k: round(v, 3) for k, v in m.items()},
                   'ci95': {k: [round(float(np.percentile([b[k] for b in bs[ru]], q)), 3) for q in (2.5, 97.5)] for k in ('P', 'R', 'F1')}}
    for base in ('first_hit', 'single'):
        if base in bs and 'k_of_n' in bs:
            dP = np.array([b['P'] for b in bs['k_of_n']]) - np.array([b['P'] for b in bs[base]])
            dF = np.array([b['F1'] for b in bs['k_of_n']]) - np.array([b['F1'] for b in bs[base]])
            out[f'kofn_minus_{base}'] = {'dP': round(float(out['k_of_n']['P'] - out[base]['P']), 3),
                                         'dP_ci95': [round(float(np.percentile(dP, q)), 3) for q in (2.5, 97.5)],
                                         'dF1_ci95': [round(float(np.percentile(dF, q)), 3) for q in (2.5, 97.5)]}
    RES[f'R>={r0}'] = out
    emit('MATCHED', {'recall_min': r0, **out})
json.dump(RES, open(f'{OUT}/events_matched.json', 'w'), indent=1)
# fraction of false events that persist across >= half of the frames (systematic vs random errors)
pers = []
for S, truth in EV_TEST:
    for f in range(S.shape[1]):
        if f not in truth and (S[:, f] >= .25).any():
            pers.append((S[:, f] >= .25).mean())
emit('FP_PERSISTENCE', {'n_false_fractions': len(pers), 'share_in_>=50%_frames': round(float(np.mean(np.array(pers) >= .5)), 3),
                        'share_single_frame': round(float(np.mean(np.array(pers) <= .1 + 1e-9)), 3)})
# PR fronts on TEST for the figure
fig, ax = plt.subplots(figsize=(6, 4.2))
for ru, mk, lab in [('single', 'o', 'один кадр'), ('first_hit', 's', 'перше спрацювання (k = 1)'), ('k_of_n', '^', 'k з N (запропонований)')]:
    pts = sorted({(round(x['R'], 3), round(x['P'], 3)) for x in TESTTAB if x['rule'] == ru}); front = []; best = -1
    for r_, p_ in sorted(pts, key=lambda z: -z[0]):
        if p_ > best: front.append((r_, p_)); best = p_
    xs, ys = zip(*sorted(front)); ax.plot(xs, ys, marker=mk, ms=4, label=lab)
ax.set_xlabel('Повнота подій (recall)'); ax.set_ylabel('Точність подій (precision)'); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{OUT}/events_pr_test.png', dpi=200); plt.close(fig)
# ---------- MLflow (retry of cell 3 logging) ----------
mlflow.set_experiment('waste-cv-diploma')
with mlflow.start_run(run_name=f'EVAL_{BEST}'):
    mlflow.log_params({'best_by_val': BEST, 'bootstrap_B': 1000, 'episode_N': N_FR})
    for rid, t in TEST.items(): mlflow.log_metric(f'test_mAP50_{rid}', t['mAP50'])
    mlflow.log_metric('paired_diff_mAP50', PAIRED['diff'])
    for ru, e in EVT.items():
        if 'P' in e: mlflow.log_metrics({f'event_P_{ru}': e['P'], f'event_R_{ru}': e['R'], f'event_F1_{ru}': e['F1']})
    for k, v in RES['R>=0.5'].items():
        if 'P' in v: mlflow.log_metrics({f'matched05_P_{k}': v['P'], f'matched05_R_{k}': v['R']})
    for r in DEPLOY['rows']: mlflow.log_metric(f"size_MB_{r['format'].replace(' ', '_')}", r['size_MB'])
    mlflow.log_artifacts(OUT, artifact_path='eval')
os.makedirs('/content/drive/MyDrive/Dyplom/mlflow', exist_ok=True)
shutil.copy('/content/mlflow.db', '/content/drive/MyDrive/Dyplom/mlflow/mlflow.db')
# runs table for the thesis appendix
import pandas as pd
rs = mlflow.search_runs(search_all_experiments=True)
cols = [c for c in rs.columns if c.startswith(('params.', 'metrics.')) or c in ('run_id', 'tags.mlflow.runName', 'start_time')]
rs[cols].to_csv(f'{OUT}/mlflow_runs.csv', index=False)
emit('MLFLOW', {'runs': len(rs), 'experiments': rs['experiment_id'].nunique()})
print('=== CELL5_DONE ===')
