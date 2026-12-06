"""Figure for section 3: logistics simulation results (experiments/logistics_results.json)."""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'plots', 'logistics.png')
plt.rcParams['font.family'] = 'DejaVu Serif'
R = json.load(open(os.path.join(HERE, 'logistics_results.json')))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
rec = R['recall']
x = [float(r['config'].split('=')[1]) for r in rec]
ax[0].errorbar(x, [r['overflow_h'] for r in rec], yerr=[r['overflow_h_sd'] for r in rec], marker='o', capsize=3, color='#2b6cb0')
ax[0].set_xlabel('Повнота подій переповнення модуля CV')
ax[0].set_ylabel('Контейнеро-години переповнення')
ax[0].grid(alpha=.3)
ax[0].set_title('а) вплив якості CV (10 % датчиків несправні)', fontsize=10)
ax2 = ax[0].twinx()
ax2.plot(x, [r['km'] for r in rec], ls='--', marker='s', color='#c05621')
ax2.set_ylabel('Пробіг, км', color='#c05621')
P = R['policies']
names = ['Графік\n(1,2,3,7)', 'Графік\n(1,1,2,7)', 'Датчики,\nбез збоїв', 'Датчики,\n10 % збоїв', 'Датчики+CV,\n10 % збоїв']
ax[1].bar(range(5), [p['km'] for p in P], yerr=[p['km_sd'] for p in P], color='#8fb3d9', capsize=3)
ax[1].set_xticks(range(5))
ax[1].set_xticklabels(names, fontsize=7.5)
ax[1].set_ylabel('Пробіг, км')
ax[1].set_title('б) пробіг (стовпці) і переповнення (підписи)', fontsize=10)
for i, p in enumerate(P):
    ax[1].text(i, p['km'] + p['km_sd'] + 50, f"{p['overflow_h']:.0f} год", ha='center', fontsize=8)
ax[1].set_ylim(0, max(p['km'] for p in P) * 1.22)
ax[1].grid(axis='y', alpha=.3)
fig.tight_layout()
fig.savefig(out, dpi=200)
