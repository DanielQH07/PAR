"""CPU: (1) H1 flood table for three seeds under one rule; (2) paired image bootstrap of H differences.
Rule: predicted = tau_eff <= 0 (metrics.json); observed = >90% of held-out images positive at 0.5, excluding attributes
already above 90% for C0 (same seed, fold). 'scored' = attribute has at least one held-out positive."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

FOLDS, SEEDS = ('Market1501', 'PA100k', 'PETA'), ('605', '606', '607')


def load(c, s, f):
    d = Path(f'runs/lodo/G1_{c}_s{s}/{f}')
    p = np.load(d / 'probe.npz')
    return p['logits'], p['labels'] > 0.5, json.load(open(d / 'metrics.json'))['tct']


def flood():
    rows = []
    for s in SEEDS:
        for f in FOLDS:
            base = (load('C0', s, f)[0] > 0).mean(0) > .9
            for c in 'C1 C2 C3 C4 C5 C6 C7 C8a C8b C8c C8d C10 C11a C12 C12all C13'.split():
                z, y, t = load(c, s, f)
                tau = np.array(t['tau_eff'], float)
                rate = (z > 0).mean(0)
                for j, n in enumerate(t['attribute_names']):
                    rows.append(dict(seed=s, fold=f, config=c, attribute=n, tau=tau[j], rate=rate[j], true_rate=y[:, j].mean(),
                                     scored=y[:, j].any(), predicted=tau[j] <= 0, observed=(rate[j] > .9) and not base[j]))
    d = pd.DataFrame(rows)
    d.to_csv('analysis/flood_3seeds.csv', index=False)
    for name, g in (('all', d), ('scored only', d[d.scored])):
        t = g.groupby(['config', 'seed']).apply(lambda x: pd.Series(dict(
            pred=int(x.predicted.sum()), hit=int((x.predicted & x.observed).sum()), false_alarm=int((x.predicted & ~x.observed).sum()),
            unexpected=int((~x.predicted & x.observed).sum()))))
        print(name); print(t[(t.pred > 0) | (t.unexpected > 0)])
    m = d[d.predicted & ~d.observed]
    print(m[['seed', 'fold', 'config', 'attribute', 'tau', 'rate']].round(4).to_string())


def stats(z, y, thr=0.0):
    v = y.any(0)
    p, y = (z > thr)[:, v], y[:, v]
    return p, y


def H(p, y, w):
    tp, pos = w @ (p & y), w @ y
    n = w.sum()
    tn, neg = w @ (~p & ~y), n - pos
    ma = ((tp / np.maximum(pos, 1e-9) + tn / np.maximum(neg, 1e-9)) / 2).mean()
    inter = (p & y).sum(1)
    pr, rc = (w @ (inter / np.maximum(p.sum(1), 1e-20))) / n, (w @ (inter / np.maximum(y.sum(1), 1e-20))) / n
    f1 = 2 * pr * rc / (pr + rc)
    return 2 * ma * f1 / (ma + f1)


def boot(pairs, B=1000):
    rng = np.random.default_rng(0)
    W = {}
    for a, b in pairs:
        d = np.zeros(B + 1)
        for f in FOLDS:
            n = len(load(a, '605', f)[1])
            if f not in W:
                W[f] = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=B)]).astype(np.float32)
            for s in SEEDS:
                pa, ya = stats(*load(a, s, f)[:2])
                pb, yb = stats(*load(b, s, f)[:2])
                for k, w in enumerate(W[f]):
                    d[k] += (H(pa, ya, w) - H(pb, yb, w)) * 100 / 9
        lo, hi = np.percentile(d[1:], [2.5, 97.5])
        print(f'{a}-{b}: {d[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]', flush=True)


if __name__ == '__main__':
    flood() if sys.argv[1] == 'flood' else boot([p.split('-') for p in sys.argv[2:]], 300)
