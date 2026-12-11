"""K5 (CPU): pre-registered tau_eff per attribute x config x LODO fold (H1 prediction).

Usage: python analysis/tau_table.py [--csv ann/train/gt.csv] [--out analysis/tau_table_D1.csv]
Counting mirrors src/train.py: a (domain, attribute) pair is annotated iff it has >= min_positives positives.
A degenerate config (tau_eff <= 0) predicts positive for every image; tau_eff < flood_tau is flagged as likely
flooding (> 90% positive) since only images with eta below tau_eff are then predicted negative.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import tct  # noqa: E402

DOMAINS = ('Market1501', 'PA100k', 'PETA')
# name: (pos_power, eps, weight_mode, cap, scope, kappa)
CONFIGS = {
    'C0': (0.0, 0.0, 'target', 0.0, 'all', None),
    'C1': (0.5, 0.1, 'target', 0.0, 'all', None),
    'C2': (0.5, 0.1, 'hard', 0.0, 'all', None),
    'C3': (0.5, 0.0, 'hard', 0.0, 'all', None),
    'C4': (0.75, 0.1, 'target', 0.0, 'all', None),
    'C5': (0.75, 0.1, 'hard', 0.0, 'all', None),
    'C6': (1.0, 0.1, 'hard', 0.0, 'all', None),
    'C7': (0.5, 0.1, 'target', 0.38, 'all', None),
    'C8a': (None, 0.1, 'hard', 0.0, 'annotated', 0.25),
    'C8b': (None, 0.1, 'hard', 0.0, 'annotated', 0.5),
    'C8c': (None, 0.1, 'hard', 0.0, 'annotated', 0.75),
    'C8d': (None, 0.1, 'hard', 0.0, 'annotated', 1.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='ann/train/gt.csv')
    ap.add_argument('--out', default='analysis/tau_table_D1.csv')
    ap.add_argument('--min-positives', type=int, default=1)
    ap.add_argument('--flood-tau', type=float, default=0.02)
    a = ap.parse_args()
    with open(a.csv) as f:
        rows = list(csv.reader(f))
    names, rows = rows[0][1:], rows[1:]
    paths = [r[0] for r in rows]
    labels_all = np.asarray([[float(v) for v in r[1:]] for r in rows], dtype=np.float32)
    dom_all = np.asarray([DOMAINS.index(p.split('/')[0]) for p in paths])
    out, flood = [], {}
    for held in DOMAINS:
        keep = dom_all != DOMAINS.index(held)
        labels, domains = labels_all[keep], dom_all[keep]
        counts = np.bincount(domains, minlength=3)
        annotated = np.stack([labels[domains == d].sum(0) >= a.min_positives if counts[d] else np.ones(len(names), bool)
                              for d in range(3)]).astype(np.float32)
        for cname, (pp, eps, mode, cap, scope, kappa) in CONFIGS.items():
            pos, tot = tct.scope_counts(labels, domains, annotated, scope)
            pi = np.clip(pos / np.maximum(tot, 1), 1e-4, 1 - 1e-4)
            if kappa is not None:
                w = tct.tct_weight(tct.tct_tau(pi, kappa))
            else:
                w = tct.legacy_pos_weight(pos, tot, pp, scope)
            tau = tct.tau_eff_for(w, eps, mode, cap)
            pi_ann = tct.scope_counts(labels, domains, annotated, 'annotated')
            pi_ann = pi_ann[0] / np.maximum(pi_ann[1], 1)
            for j, n in enumerate(names):
                deg = tau[j] <= 0
                fl = deg or tau[j] < a.flood_tau
                if fl:
                    flood.setdefault((cname, held), []).append(n)
                out.append(dict(config=cname, fold=held, attribute=n, pi_all=f'{pos[j] / max(tot[j], 1):.5f}'
                                if scope == 'all' else f'{pi[j]:.5f}', pi_annotated=f'{pi_ann[j]:.5f}',
                                n_domains_annotated=int(annotated[:, j].sum() - (counts == 0).sum()),
                                w=f'{w[j]:.4f}', tau_eff=f'{tau[j]:.5f}', degenerate=int(deg),
                                predicted_flood=int(fl),
                                expected_pos_rate='1.0' if deg else ''))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    print(f'wrote {a.out} ({len(out)} rows)')
    for (c, h), v in sorted(flood.items()):
        print(f'{c:4s} {h:10s} flood ({len(v)}): {", ".join(v)}')


if __name__ == '__main__':
    main()
