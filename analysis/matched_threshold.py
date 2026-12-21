"""Analytical threshold matching (no tuned parameters).

For a pure weighted-BCE loss with coefficients (A1, B1, A0, B0) the pointwise-optimal output is p*(eta).
Deciding at a common *posterior* threshold tau* therefore means thresholding the output at p*(tau*).
Two targets:  bce  -> tau* = 0.5 for every attribute (operating point of plain BCE at 0.5)
              caps -> tau* = tau_eff of C7 (same seed/fold) per attribute
Runs whose loss has no closed form (stored tau_eff NaN) or whose rebuilt coefficients do not reproduce the
stored tau_eff are skipped.  Output: analysis/matched_threshold.csv  (H on the held-out domain).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis')]
import tct  # noqa: E402
import threshold_audit as ta  # noqa: E402

OUT = ROOT / 'analysis/matched_threshold.csv'


def coef_of(m):
    t, eps = m['tct'], m['label_smoothing']
    w = np.array(t['pos_weight'], dtype=np.float64)
    tau = np.array([np.nan if v is None else v for v in t['tau_eff']], dtype=np.float64)
    if np.isnan(tau).any():
        return None, tau
    if t.get('caps_control') == 'neg-target':
        tp, tn = 1 - eps / 2, np.array(t['neg_target'])
        c = (w * tp, w * (1 - tp), tn, 1 - tn)
    else:
        c = tct.coefficients(w, eps, 'hard' if t['weight_mode'] == 'jia' else t['weight_mode'], m.get('neg_pstar_cap') or 0.0,
                             bool(m.get('smooth_positives_only')), np.array(t.get('neg_weight', 1.0)))
    if np.abs(tct.tau_eff(*c) - tau).max() > 1e-5:
        return None, tau
    return c, tau


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main(manifest=ROOT / 'analysis/posthoc_manifest.csv', output=OUT):
    man = pd.read_csv(manifest, dtype={'seed': str})
    man = man[(man.status == 'ok') & man.protocol.eq('G1') & ~man.config.str.match(r'(BB|CRT|GRADX?|EXT)_')]
    rows, skipped = [], []
    for r in man.itertuples():
        c = r.config
        d = ROOT / (f'runs/lodo/{c}_s{r.seed}/{r.fold}' if '_' in c else f'runs/lodo/G1_{c}_s{r.seed}/{r.fold}')
        m = json.load(open(d / 'metrics.json'))
        coef, tau = coef_of(m)
        if coef is None:
            skipped.append(c)
            continue
        ref = ('E9L_C7' if c.startswith('E9L_') else 'C7')
        dref = ROOT / (f'runs/lodo/{ref}_s{r.seed}/{r.fold}' if '_' in ref else f'runs/lodo/G1_{ref}_s{r.seed}/{r.fold}')
        if not (dref / 'metrics.json').exists():
            dref = ROOT / f'runs/lodo/G1_C7_s{r.seed}/{r.fold}'
        tau7 = np.array(json.load(open(dref / 'metrics.json'))['tct']['tau_eff'])
        h = np.load(d / 'probe.npz')
        for name, ts in (('bce', np.full_like(tau, 0.5)), ('caps', tau7)):
            thr = logit(tct.p_star(ts, *coef))
            H, mA, F1 = ta.heldout(h['logits'], h['labels'], r.fold, thr)
            rows.append(dict(config=c, seed=r.seed, fold=r.fold, strategy=f'matched_{name}', H=H, mA=mA, F1=F1))
    pd.DataFrame(rows).to_csv(output, index=False)
    print('wrote', output, len(rows), 'skipped (no closed form):', sorted(set(skipped)))


if __name__ == '__main__':
    main()
