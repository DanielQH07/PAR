"""K6 / H4 (CPU): post-hoc threshold strategies vs. TCT trained end-to-end, on LODO held-out domains.

All thresholds are chosen on the SOURCE validation split (probe_val.npz); the held-out domain is used only to score
(oracle rows excepted). Strategies, per run:
  fixed      : threshold 0.5 (z > 0)
  glob_val   : one logit offset shared by all attributes, tuned on source val
  attr_val   : per-attribute logit thresholds, coordinate ascent on source-val H (2 passes)
  kappa_val  : prior rule sigma(z) > pi_j^k 0.5^(1-k) (pi_j = annotated-scope training prior), k tuned on source val
  attr_oracle: per-attribute thresholds tuned on the held-out domain itself (reference only)
Score = challenge scorer (per-domain H of mA and instance F1, averaged over domains; attributes without positives in
a domain are excluded). Source-val selection averages H over the two source domains.
Usage: python analysis/threshold_audit.py --seeds 605 [--configs C0 C3 ...] --out analysis/threshold_audit_s605.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate_cached_head import challenge_score  # noqa: E402

FOLDS = ('Market1501', 'PA100k', 'PETA')
DOMAINS = FOLDS
EPS = 1e-20
GRID = np.arange(-4, 4.01, 0.25)


class DomainScorer:
    """Exact replica of the challenge scorer for one domain, with O(N) updates of one attribute's predictions."""

    def __init__(self, z, y):
        self.z, self.y = z, y.astype(bool)
        self.valid = np.flatnonzero(self.y.sum(0) > 0)
        self.gtpos_img = self.y[:, self.valid].sum(1).astype(float)
        self.gpos = self.y.sum(0).astype(float)
        self.gneg = (~self.y).sum(0).astype(float)

    def reset(self, thr):
        self.thr = np.array(thr, dtype=float)
        p = self.z > self.thr
        self.pred = p
        v = self.valid
        self.inter = (p[:, v] & self.y[:, v]).sum(1).astype(float)
        self.npred = p[:, v].sum(1).astype(float)
        self.tp = (p & self.y).sum(0).astype(float)
        self.tn = (~p & ~self.y).sum(0).astype(float)

    def _h(self, inter, npred, tp, tn):
        v = self.valid
        ma = np.mean((tp[v] / (self.gpos[v] + EPS) + tn[v] / (self.gneg[v] + EPS)) / 2)
        prec = np.mean(inter / (npred + EPS))
        rec = np.mean(inter / (self.gtpos_img + EPS))
        f1 = 2 * prec * rec / (prec + rec + EPS)
        return 2 * ma * f1 / max(ma + f1, 1e-12), ma, f1

    def score(self):
        return self._h(self.inter, self.npred, self.tp, self.tn)

    def try_attr(self, j, t):
        """H if attribute j used threshold t (state unchanged). Returns (H, new column)."""
        new = self.z[:, j] > t
        old = self.pred[:, j]
        tp, tn = self.tp.copy(), self.tn.copy()
        yj = self.y[:, j]
        tp[j], tn[j] = (new & yj).sum(), (~new & ~yj).sum()
        if j in self.valid_set:
            d_int = (new & yj).astype(float) - (old & yj)
            d_pred = new.astype(float) - old
            return self._h(self.inter + d_int, self.npred + d_pred, tp, tn)[0], new, tp, tn, d_int, d_pred
        return self._h(self.inter, self.npred, tp, tn)[0], new, tp, tn, 0.0, 0.0

    def commit(self, j, t, new, tp, tn, d_int, d_pred):
        self.thr[j] = t
        self.pred[:, j] = new
        self.tp, self.tn = tp, tn
        self.inter = self.inter + d_int
        self.npred = self.npred + d_pred


def make(z, y, doms):
    out = []
    for d in sorted(set(doms.tolist())):
        s = DomainScorer(z[doms == d], y[doms == d])
        s.valid_set = set(s.valid.tolist())
        out.append(s)
    return out


def mean_h(scorers, thr):
    for s in scorers:
        s.reset(thr)
    return float(np.mean([s.score()[0] for s in scorers]))


def coordinate_ascent(scorers, n_attr, passes=2):
    thr = np.zeros(n_attr)
    for s in scorers:
        s.reset(thr)
    for _ in range(passes):
        for j in range(n_attr):
            best_t, best_h, best = thr[j], None, None
            for t in GRID:
                trial = [s.try_attr(j, t) for s in scorers]
                h = np.mean([r[0] for r in trial])
                if best_h is None or h > best_h + 1e-12:
                    best_t, best_h, best = t, h, trial
            for s, r in zip(scorers, best):
                s.commit(j, best_t, *r[1:])
            thr[j] = best_t
    return thr


def heldout(z, y, held, thr):
    m = challenge_score(y, 1 / (1 + np.exp(-(z - thr))), [held] * len(y))
    return m['Challenge_Avg'], m['mA'], m['Inst_F1']


def annotated_prior(names, held, min_pos=1):
    rows = list(csv.reader(open('ann/train/gt.csv')))[1:]
    lab = np.asarray([[float(v) for v in r[1:]] for r in rows if not r[0].startswith(held + '/')])
    dom = np.asarray([r[0].split('/')[0] for r in rows if not r[0].startswith(held + '/')])
    pos, tot = np.zeros(len(names)), np.zeros(len(names))
    for d in set(dom.tolist()):
        m = dom == d
        ann = lab[m].sum(0) >= min_pos
        pos += np.where(ann, lab[m].sum(0), 0)
        tot += np.where(ann, m.sum(), 0)
    return np.clip(pos / np.maximum(tot, 1), 1e-4, 1 - 1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', default=['605'])
    ap.add_argument('--configs', nargs='+', default='C0 C1 C2 C3 C5 C6 C7 C8a C8b C8c C8d C9'.split())
    ap.add_argument('--out', type=Path, default=Path('analysis/threshold_audit.csv'))
    a = ap.parse_args()
    names = next(csv.reader(open('ann/train/gt.csv')))[1:]
    rows, checked = [], False
    for seed in a.seeds:
        for held in FOLDS:
            pi = annotated_prior(names, held)
            for c in a.configs:
                d = Path(f'runs/lodo/G1_{c}_s{seed}/{held}')
                if not (d / 'probe_val.npz').exists():
                    continue
                v, h = np.load(d / 'probe_val.npz'), np.load(d / 'probe.npz')
                vs = make(v['logits'], v['labels'], v['domains'])
                zh, yh = h['logits'], h['labels']
                if not checked:  # replica == official scorer
                    ref = challenge_score(v['labels'], 1 / (1 + np.exp(-v['logits'])), v['domains'])['Challenge_Avg']
                    assert abs(mean_h(vs, np.zeros(len(names))) - ref) < 1e-9, 'fast scorer mismatch'
                    checked = True
                res = {'fixed': (np.zeros(len(names)), mean_h(vs, np.zeros(len(names))))}
                g = max(GRID, key=lambda o: mean_h(vs, np.full(len(names), o)))
                res['glob_val'] = (np.full(len(names), g), mean_h(vs, np.full(len(names), g)))
                t = coordinate_ascent(vs, len(names))
                res['attr_val'] = (t, mean_h(vs, t))
                ks = np.round(np.arange(0, 1.001, 0.05), 2)
                kthr = {k: np.log(tau / (1 - tau)) for k in ks for tau in [pi ** k * 0.5 ** (1 - k)]}
                kb = max(ks, key=lambda k: mean_h(vs, kthr[k]))
                res['kappa_val'] = (kthr[kb], mean_h(vs, kthr[kb]))
                hs = make(zh, yh, np.full(len(yh), held))
                for s in hs:
                    s.valid_set = set(s.valid.tolist())
                to = coordinate_ascent(hs, len(names))
                res['attr_oracle'] = (to, np.nan)
                for strat, (thr, val_h) in res.items():
                    H, mA, F1 = heldout(zh, yh, held, thr)
                    rows.append(dict(seed=seed, fold=held, config=c, strategy=strat, val_H=val_h, H=H, mA=mA, F1=F1,
                                     kappa=kb if strat == 'kappa_val' else '', offset=g if strat == 'glob_val' else ''))
                print(seed, held, c, ' '.join(f"{r['strategy']}={r['H']:.4f}" for r in rows[-len(res):]), flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
