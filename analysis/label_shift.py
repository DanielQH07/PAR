"""E5/E6: label-shift baselines on saved logits (CPU only, no training).

For each run/fold:
  1. calibrate each attribute on SOURCE validation (probe_val.npz): p = sigmoid(a z + b), fitted by NLL on the
     annotated pairs (bias-corrected temperature scaling, BCTS; Alexandari et al. 2020);
  2. estimate the held-out prior pi_t per attribute by EM on the UNLABELLED held-out logits (Saerens et al. 2002),
     starting from the source prior pi_s; posteriors are re-weighted by pi_t/pi_s;
  3. decide with one of the rules below and score with the challenge scorer (held-out labels used only here).

Rules (all chosen without held-out labels):
  bcts05        calibrated source posterior > 0.5 (no shift correction)
  em05          EM-corrected posterior > 0.5
  em_prior      EM-corrected posterior > pi_t            (mA-optimal under the target prior)
  em_kappa      EM-corrected posterior > pi_t^k 0.5^(1-k), k chosen on source val with pi_s  ("TCT-shift")
  src_kappa     calibrated source posterior > pi_s^k 0.5^(1-k), same k (TCT threshold without EM, reference)

The setting is transductive (uses the unlabelled held-out images); report it separately from inductive results.
  python analysis/label_shift.py --seeds 605 606 --configs C0 C1 C2 C5 C7 C8b C8c --out analysis/label_shift.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate_cached_head import challenge_score  # noqa: E402

FOLDS = ('Market1501', 'PA100k', 'PETA')
KAPPAS = np.round(np.arange(0, 1.0001, 0.05), 2)


def fit_bcts(z, y, m, iters=200):
    """Per-attribute a, b minimising masked NLL of sigmoid(a z + b). z, y, m: (N, J)."""
    zt, yt, mt = (torch.tensor(v, dtype=torch.float64) for v in (z, y, m))
    a = torch.ones(z.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(z.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=1, max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        nll = torch.nn.functional.binary_cross_entropy_with_logits(a * zt + b, yt, reduction='none')
        loss = (nll * mt).sum() / mt.sum()
        loss.backward()
        return loss
    opt.step(closure)
    return a.detach().numpy(), b.detach().numpy()


def em_prior(p, pi_s, iters=200, tol=1e-7):
    """Saerens EM for each column of p (calibrated source posteriors on unlabelled target data)."""
    pi_s = np.clip(pi_s, 1e-4, 1 - 1e-4)
    pi_t = pi_s.copy()
    for _ in range(iters):
        num = p * pi_t / pi_s
        q = num / (num + (1 - p) * (1 - pi_t) / (1 - pi_s))
        new = np.clip(q.mean(0), 1e-4, 1 - 1e-4)
        if np.abs(new - pi_t).max() < tol:
            pi_t = new
            break
        pi_t = new
    num = p * pi_t / pi_s
    return pi_t, num / (num + (1 - p) * (1 - pi_t) / (1 - pi_s))


def h(labels, pred, held):
    return challenge_score(labels, pred.astype(np.float64), [held] * len(labels))


def run_fold(run, fold):
    v = np.load(run / fold / 'probe_val.npz', allow_pickle=True)
    t = np.load(run / fold / 'probe.npz', allow_pickle=True)
    acc = json.loads((run / fold / 'class_accounting.json').read_text())
    avail = np.asarray(acc['availability'], dtype=bool)
    m = avail[[FOLDS.index(d) for d in v['domains']]].astype(np.float64)
    a, b = fit_bcts(v['logits'], v['labels'], m)
    pi_s = (v['labels'] * m).sum(0) / np.maximum(m.sum(0), 1)
    ps = 1 / (1 + np.exp(-(a * v['logits'] + b)))
    # kappa on source val: per-domain challenge score of the source validation (labels of the source only)
    best_k, best = 0.0, -1
    for k in KAPPAS:
        tau = np.clip(pi_s, 1e-4, 1) ** k * 0.5 ** (1 - k)
        s = challenge_score(v['labels'], (ps > tau).astype(np.float64), v['domains'])['Challenge_Avg']
        if s > best:
            best_k, best = float(k), s
    pt_src = 1 / (1 + np.exp(-(a * t['logits'] + b)))
    pi_t, pt = em_prior(pt_src, pi_s)
    tau_src = np.clip(pi_s, 1e-4, 1) ** best_k * 0.5 ** (1 - best_k)
    tau_tgt = pi_t ** best_k * 0.5 ** (1 - best_k)
    y = t['labels']
    rules = {'raw0': t['logits'] > 0, 'bcts05': pt_src > 0.5, 'em05': pt > 0.5, 'em_prior': pt > pi_t,
             'em_kappa': pt > tau_tgt, 'src_kappa': pt_src > tau_src}
    true_pi = y.mean(0)
    err_src = float(np.abs(pi_s - true_pi).mean())
    err_em = float(np.abs(pi_t - true_pi).mean())
    out = []
    for name, pred in rules.items():
        s = h(y, pred, fold)
        out.append(dict(rule=name, H=s['Challenge_Avg'], mA=s['mA'], F1=s['Inst_F1'], kappa=best_k,
                        prior_mae_src=err_src, prior_mae_em=err_em))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', default=['605'])
    ap.add_argument('--configs', nargs='+', default=['C0', 'C1', 'C2', 'C5', 'C7', 'C8b', 'C8c'])
    ap.add_argument('--prefix', default='G1', help='run tag prefix, e.g. G1 (challenge LODO) or L1 (official LOO)')
    ap.add_argument('--out', type=Path, default=Path('analysis/label_shift.csv'))
    a = ap.parse_args()
    rows = []
    for seed in a.seeds:
        for c in a.configs:
            run = Path(f'runs/lodo/{a.prefix}_{c}_s{seed}')
            for fold in FOLDS:
                if not (run / fold / 'probe_val.npz').exists():
                    continue
                for r in run_fold(run, fold):
                    rows.append(dict(seed=seed, config=c, fold=fold, **r))
            done = [r for r in rows if r['seed'] == seed and r['config'] == c]
            if len({r['fold'] for r in done}) == 3:
                summ = {rule: 100 * np.mean([r['H'] for r in done if r['rule'] == rule]) for rule in
                        dict.fromkeys(r['rule'] for r in done)}
                print(seed, c, '  '.join(f'{k}={v:.2f}' for k, v in summ.items()), flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', a.out, len(rows), 'rows')


if __name__ == '__main__':
    main()
