"""Direct test of the implicit threshold: BCE (C0) cut at tau_eff of ASL/FOCAL/SPA vs that loss cut at 0.5; plus AP."""
import sys, json, itertools as it
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R/'src'), str(R/'analysis')]
import threshold_audit as ta
from ext_losses import ETA, Z
def one(j):
    s, f = j; out = []
    L = lambda n: np.load(R/f'runs/lodo/{n}_s{s}/{f}/probe.npz')
    c0 = L('G1_C0'); y = c0['labels']; n = y.shape[1]
    pi = np.array(json.load(open(R/f'runs/lodo/G1_C0_s{s}/{f}/metrics.json'))['tct']['prior'])
    ok = (y.sum(0) > 0) & (y.sum(0) < len(y))
    def add(name, z, t):
        H, mA, F = ta.heldout(z, y, f, np.full(n, t)); out.append(dict(name=name, seed=s, fold=f, H=100*H, mA=100*mA, F1=100*F, pos=100*(z > t).mean()))
    def aps(name, z):
        a = np.array([100*ap(y[:, k], z[:, k]) if ok[k] else np.nan for k in range(n)])
        out[-1].update(AP_rare=np.nanmean(a[pi < .05]), AP=np.nanmean(a))
    add('C0@0.5', c0['logits'], 0.); aps('', c0['logits'])
    z7 = L('G1_C7')['logits']; add('C7@0.5', z7, 0.); aps('', z7)
    for k in ETA:
        tau = float(np.interp(0, Z, ETA[k])); z = L(f'EXT_C{k}')['logits']
        add(f'{k}@0.5', z, 0.); aps('', z); add(f'C0@tau_{k}', c0['logits'], np.log(tau/(1-tau)))
    return out
if __name__ == '__main__':
    with Pool(9) as p: d = pd.DataFrame(sum(p.map(one, it.product((605, 606, 607), ta.FOLDS)), []))
    d.to_csv(R/'analysis/ext_direct.csv', index=False)
    print(d.groupby('name').mean(numeric_only=True).drop(columns='seed').round(2).to_string())
