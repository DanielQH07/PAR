"""Group B: AP on rare (train prior < 5%) vs other labels for the matched-threshold configs."""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
R = Path(__file__).resolve().parents[1]
F = ['PA100k', 'PETA', 'Market1501']
def one(j):
    fam, c, s, f = j
    if fam == 'COCO_FT':
        lab = np.load(R/'runs/coco_e8/labels.npz'); y = lab['y_test']; pi = lab['y_train'][~lab['is_val']].mean(0)
        z = np.load(R/f'runs/coco_e8/logits_ft/{c}_s{s}.npz')['test']
    else:
        d = R/f'runs/lodo/{fam}_{c}_s{s}/{f}'
        h = np.load(d/'probe.npz'); z, y = h['logits'], h['labels']
        pi = np.array(json.load(open(d/'metrics.json'))['tct']['prior'])
    ok = (y.sum(0) > 0) & (y.sum(0) < len(y))
    a = np.array([100*ap(y[:, k], z[:, k]) if ok[k] else np.nan for k in range(y.shape[1])])
    return dict(fam=fam, config=c, seed=s, fold=f, AP_rare=np.nanmean(a[pi < .05]), AP_other=np.nanmean(a[pi >= .05]))
if __name__ == '__main__':
    J = [('E9L', c, s, f) for c in ('C7', 'C16', 'C12all') for s in (605, 606) for f in F]
    J += [(m, c, s, f) for m in ('BB', 'CRT') for c in ('C7', 'C16', 'C12all') for s in (605, 606, 607) for f in F]
    J += [('COCO_FT', c, s, 'val') for c in ('C0', 'C7', 'C16', 'C12all') for s in (605, 606)]
    with Pool(12) as p: d = pd.DataFrame(p.map(one, J))
    d.to_csv(R/'analysis/groupB_ap.csv', index=False)
    print(d.groupby(['fam', 'config'])[['AP_rare', 'AP_other']].mean().round(2))
    for m, g in d.groupby('fam'):
        x = g.set_index(['seed', 'fold', 'config']).AP_rare.unstack()
        for c in ('C7', 'C16'):
            e = x[c]-x.C12all; print(m, c, '- C12all rare AP', round(e.mean(), 2), f'{(e>0).sum()}/{len(e)}')
