"""Losses outside the weighted-BCE family on PAR (EXT_C{ASL,FOCAL,SPA}) against C0/C7.

Each loss has a stationary condition eta/(1-eta) = r(z) (focusing factors are detached in train.py), so the
logit threshold for a posterior threshold tau* is r^-1(tau*/(1-tau*)). `matched` uses tau* = tau_eff of C7.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / 'src'), str(R / 'analysis')]
import threshold_audit as ta  # noqa: E402

Z = np.linspace(-12, 12, 240001)
P = 1 / (1 + np.exp(-Z))
sig = lambda x: 1 / (1 + np.exp(-x))
# (|d loss_neg/dz|, |d loss_pos/dz|) on the grid; eta = neg / (neg + pos)
GR = {'ASL': (np.clip(P - .05, 0, None) ** 4 * P * (1 - P) / np.minimum(1 - P + .05, 1), (1 - P) ** 2),
      'FOCAL': (P ** 3, (1 - P) ** 3),
      'SPA': (3 / 5 * sig(3 * (Z - 1)), 1 - P)}
ETA = {k: n / (n + p) for k, (n, p) in GR.items()}


def thr(loss, tau):
    e = ETA[loss]
    assert (np.diff(e) >= -1e-12).all(), loss
    return Z[np.clip(np.searchsorted(e, tau), 0, len(Z) - 1)]


if __name__ == '__main__':
    print('implicit posterior threshold at output 0.5:', {k: round(float(np.interp(0, Z, e)), 4) for k, e in ETA.items()})
    if '--check' in sys.argv:
        sys.exit()
    a = pd.read_csv(R / 'analysis/posthoc_all.csv', dtype={'seed': str})
    a = a[(a.protocol == 'G1') & a.config.isin(['C0', 'C7', 'EXT_CASL', 'EXT_CFOCAL', 'EXT_CSPA'])]
    rows = [a[['config', 'seed', 'fold', 'strategy', 'H']]]
    m = pd.read_csv(R / 'analysis/matched_threshold.csv', dtype={'seed': str})
    rows.append(m[m.config.isin(['C0', 'C7']) & (m.strategy == 'matched_caps')][['config', 'seed', 'fold', 'strategy', 'H']])
    for k in ETA:
        for d in sorted((R / 'runs/lodo').glob(f'EXT_C{k}_s60?/*')):
            if not (d / 'metrics.json').exists():
                continue
            s = d.parent.name[-3:]
            tau = np.array(json.load(open(R / f'runs/lodo/G1_C7_s{s}/{d.name}/metrics.json'))['tct']['tau_eff'])
            h = np.load(d / 'probe.npz')
            rows.append(pd.DataFrame([dict(config=f'EXT_C{k}', seed=s, fold=d.name, strategy='matched_caps',
                                           H=ta.heldout(h['logits'], h['labels'], d.name, thr(k, tau))[0])]))
    t = pd.concat(rows)
    t['H'] *= 100
    t.to_csv(R / 'analysis/ext_losses.csv', index=False)
    g = t.groupby(['config', 'strategy']).H.mean().unstack()[['fixed', 'matched_caps', 'attr_val', 'attr_oracle']]
    print(g.round(2).to_string())
    print('range', (g.max() - g.min()).round(2).to_dict(), 'runs', t[t.strategy == 'fixed'].groupby('config').size().to_dict())
