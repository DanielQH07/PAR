"""CPU: H, mA, F1 (0.5), AUC, AP per config, mean over folds then seeds (std over seeds), plus spread before/after thresholds."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
rows = []
for d in sorted(Path('runs/lodo').glob('G1_*/*')):
    if not (d / 'metrics.json').exists(): continue
    _, c, s = d.parent.name.split('_')
    r = json.load(open(d / 'metrics.json'))['prepare']['raw']; p = np.load(d / 'probe.npz'); y, z = p['labels'], p['logits']
    ok = (y.sum(0) > 0) & (y.sum(0) < len(y))
    rows.append(dict(config=c, seed=s[1:], fold=d.name, H=r['Challenge_Avg'] * 100, mA=r['mA'] * 100, F1=r['Inst_F1'] * 100,
                     AUC=AUC(y[:, ok], z[:, ok]) * 100, AP=AP(y[:, ok], z[:, ok]) * 100))
d = pd.DataFrame(rows); d.to_csv('analysis/per_fold_3seeds.csv', index=False)
n = d.groupby(['config', 'seed']).fold.count(); good = n[n == 3].index
m = d.groupby(['config', 'seed'])[['H', 'mA', 'F1', 'AUC', 'AP']].mean().loc[good]
t = m.groupby('config').mean().round(2); t['H_sd'] = m.groupby('config').H.std().round(2)
a = pd.read_csv('analysis/posthoc_all.csv', dtype={'seed': str}); a = a[a.protocol == 'G1']
q = a.groupby(['config', 'strategy']).H.mean().mul(100).unstack()
t = t.join(q[['glob_val', 'kappa_val', 'attr_val', 'attr_oracle']].round(2)); t.to_csv('analysis/summary_3seeds.csv')
print(t.sort_values('H', ascending=False).to_string())
x = t.dropna(subset=['attr_val'])
for k in ('H', 'glob_val', 'kappa_val', 'attr_val', 'attr_oracle'):
    v = x[k]; w = v.drop('C4'); print(k, 'range', round(v.max() - v.min(), 2), 'sd', round(v.std(), 2), '| no C4: range', round(w.max() - w.min(), 2), 'sd', round(w.std(), 2))
print('kendall fixed vs attr_val', kendalltau(x.H, x.attr_val))
soft = ['C1', 'C4', 'C7']; print('target-mode+LS attr_val', x.loc[soft].attr_val.mean(), 'AP', x.loc[soft].AP.mean(), 'AUC', x.loc[soft].AUC.mean()); h = ['C2', 'C5', 'C8b', 'C8c', 'C12all', 'C10', 'C11a']; print('hard+LS', x.loc[h].attr_val.mean(), 'AP', x.loc[h].AP.mean(), 'AUC', x.loc[h].AUC.mean())
