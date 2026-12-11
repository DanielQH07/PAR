"""Per-fold json inputs for the next TCT runs (CPU only, reads finished runs).

  caps : {attribute: tau_eff} of a CAPS run (C7), from its metrics.json  -> --tct-tau-json  (E2 TCT-match-CAPS)
  f1   : {attribute: F*} best label-F1 of a run on its SOURCE validation  -> --tct-f1-json   (TCT-F1, tau = F*/2)
         (probe_val.npz; pairs whose domain does not annotate the attribute are ignored)

  python analysis/make_tau_json.py caps --run runs/lodo/G1_C7_s605 --out research/tau/C7
  python analysis/make_tau_json.py f1   --run runs/lodo/G1_C0_s605 --out research/tau/F1star_C0
writes <out>_<fold>.json for every fold of the run; job lines use '<out>_{fold}.json'.
"""
import argparse
import json
from pathlib import Path

import numpy as np

FOLDS = ('Market1501', 'PA100k', 'PETA')
DOMAINS = FOLDS


def caps(run, fold):
    t = json.loads((run / fold / 'metrics.json').read_text())['tct']
    tau = np.clip(np.asarray([np.nan if v is None else v for v in t['tau_eff']], dtype=np.float64), 1e-3, 0.999)
    assert not np.isnan(tau).any(), 'run has no closed-form tau_eff'
    return dict(zip(t['attribute_names'], tau.tolist()))


def best_f1(scores, labels):
    order = np.argsort(-scores)
    y = labels[order]
    tp = np.cumsum(y)
    k = np.arange(1, len(y) + 1)
    pos = y.sum()
    if pos == 0:
        return 0.0
    f1 = 2 * tp / (k + pos)
    return float(f1.max())


def f1star(run, fold):
    z = np.load(run / fold / 'probe_val.npz', allow_pickle=True)
    acc = json.loads((run / fold / 'class_accounting.json').read_text())
    avail = np.asarray(acc['availability'], dtype=bool)          # (domain, attribute)
    dom = np.asarray([DOMAINS.index(d) for d in z['domains']])
    out = {}
    for j, name in enumerate(acc['attribute_names']):
        keep = avail[dom, j]
        out[name] = best_f1(z['logits'][keep, j], z['labels'][keep, j]) if keep.any() else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['caps', 'f1'])
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for fold in FOLDS:
        if not (a.run / fold / 'metrics.json').exists():
            print(f'skip {fold}: no run')
            continue
        d = caps(a.run, fold) if a.kind == 'caps' else f1star(a.run, fold)
        p = Path(f'{a.out}_{fold}.json')
        p.write_text(json.dumps(d, indent=1) + '\n')
        v = np.asarray(list(d.values()))
        print(f'{p}: {len(d)} attributes, min {v.min():.3f}, median {np.median(v):.3f}, max {v.max():.3f}')


if __name__ == '__main__':
    main()
