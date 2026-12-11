"""CPU: numbers + figures for the TCT draft from runs/lodo/G1_*_s605 probes (seed 605 only).
Scores use the challenge scorer (src/evaluate_cached_head.challenge_score) on raw logits at threshold 0.5.
Usage: PYTHONPATH=src python analysis/paper_numbers.py --fig-dir ../UPAR2027_paper_tct/figures"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate_cached_head import challenge_score  # noqa: E402

FOLDS = ('Market1501', 'PA100k', 'PETA')
CONFIGS = 'C0 C1 C2 C3 C4 C5 C6 C7 C8a C8b C8c C8d C9'.split()
FLOOD = 0.9


def score(logits, labels, held, offset=0.0):
    m = challenge_score(labels, 1 / (1 + np.exp(-(logits + offset))), [held] * len(labels))
    return m['mA'], m['Inst_F1'], m['Challenge_Avg']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', default='605')
    ap.add_argument('--fig-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('analysis/paper_numbers_s605.json'))
    a = ap.parse_args()
    a.fig_dir.mkdir(parents=True, exist_ok=True)
    names = next(csv.reader(open('ann/train/gt.csv')))[1:]
    tau = {(r['config'], r['fold'], r['attribute']): float(r['tau_eff'])
           for r in csv.DictReader(open('analysis/tau_table_D1.csv'))}
    probes = {(c, f): np.load(f'runs/lodo/G1_{c}_s{a.seed}/{f}/probe.npz') for c in CONFIGS for f in FOLDS}
    res = {'per_fold': {}, 'mean': {}, 'h1': {}, 'frontier': {}, 'flood_auc': {}}
    base_flood = {}
    for f in FOLDS:  # attributes flooded even without any class weight (C0): label prevalence, not the loss
        z = probes[('C0', f)]
        base_flood[f] = {names[j] for j in np.flatnonzero((z['logits'] > 0).mean(0) > FLOOD)}
    scatter = []
    for c in CONFIGS:
        rows = []
        for f in FOLDS:
            z = probes[(c, f)]
            L, Z = z['labels'], z['logits']
            mA, F1, H = score(Z, L, f)
            ok = [j for j in range(len(names)) if 0 < L[:, j].sum() < len(L)]
            auc = float(np.mean([roc_auc_score(L[:, j], Z[:, j]) for j in ok]))
            ap_ = float(np.mean([average_precision_score(L[:, j], Z[:, j]) for j in ok]))
            pos = (Z > 0).mean(0)
            flooded = {names[j] for j in np.flatnonzero(pos > FLOOD)} - base_flood[f]
            predicted = {n for n in names if tau.get((c, f, n), 1.0) <= 0}
            res['h1'][f'{c}/{f}'] = {'predicted': sorted(predicted), 'observed': sorted(flooded),
                                     'missed': sorted(predicted - flooded), 'unexpected': sorted(flooded - predicted)}
            for j, n in enumerate(names):
                scatter.append((c, f, n, tau.get((c, f, n), np.nan), float(pos[j]), float(L[:, j].mean())))
            rows.append(dict(H=H, mA=mA, F1=F1, AUC=auc, AP=ap_))
            res['per_fold'][f'{c}/{f}'] = rows[-1]
        res['mean'][c] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    # H3: operating point vs representation; frontier by a global logit offset (retrospective, held-out)
    offsets = np.linspace(-3, 3, 61)
    for c in CONFIGS:
        curve = np.mean([[score(probes[(c, f)]['logits'], probes[(c, f)]['labels'], f, o)[:2] for o in offsets]
                         for f in FOLDS], axis=0)
        res['frontier'][c] = curve.tolist()
    def ma_at_f1(c, target):
        curve = np.asarray(res['frontier'][c])
        i = np.argsort(curve[:, 1])
        return float(np.interp(target, curve[i, 1], curve[i, 0]))
    res['ma_at_f1_0.82'] = {c: ma_at_f1(c, 0.82) for c in CONFIGS}
    # AUC on attributes C4 floods: does the hard-mode fix (C5) also change ranking?
    for f in FOLDS:
        att = res['h1'][f'C4/{f}']['observed']
        idx = [names.index(n) for n in att]
        out = {}
        for c in ('C1', 'C4', 'C5'):
            z = probes[(c, f)]
            out[c] = float(np.mean([roc_auc_score(z['labels'][:, j], z['logits'][:, j]) for j in idx
                                    if 0 < z['labels'][:, j].sum() < len(z['labels'])] or [np.nan]))
        res['flood_auc'][f] = out
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({'mean': res['mean'], 'ma_at_f1_0.82': res['ma_at_f1_0.82'], 'flood_auc': res['flood_auc'],
                      'h1': {k: (len(v['predicted']), len(v['observed']), v['missed'], v['unexpected'])
                             for k, v in res['h1'].items() if v['predicted'] or v['observed']}}, indent=1))
    figures(res, scatter, a.fig_dir)


def figures(res, scatter, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919', 'xtick.color': '#666666',
                         'ytick.color': '#666666', 'pdf.fonttype': 42})
    BLUE, ORANGE, GRID = '#257de0', '#f47230', '#e6e6e6'
    # Fig 1: theoretical tau_eff vs observed positive-prediction rate (C1, C4: target; C2, C5: hard)
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    for cs, col, lab, mk in ((('C1', 'C4'), BLUE, 'weight on smoothed target (C1, C4)', 'o'),
                             (('C2', 'C5'), ORANGE, 'weight on hard label (C2, C5)', 's')):
        pts = [(max(t, 2e-3), p) for c, f, n, t, p, y in scatter if c in cs]
        x, y = np.array(pts).T
        ax.scatter(x, y, s=10, c=col, marker=mk, label=lab, alpha=0.75, linewidths=0.4, edgecolors='white')
    ax.axvspan(1e-3, 2.6e-3, color=GRID, zorder=0)
    ax.text(1.6e-3, 0.5, r'$\tau_{\mathrm{eff}}\leq 0$', rotation=90, va='center', ha='center', color='#666666')
    ax.axhline(FLOOD, color='#9c9c9c', lw=0.8, ls=':')
    ax.set_xscale('log')
    ax.set_xlim(1e-3, 0.6)
    ax.set_xlabel(r'$\tau_{\mathrm{eff}}$ predicted from label counts')
    ax.set_ylabel('held-out crops predicted positive')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / 'tau_vs_rate.pdf')
    fig.savefig('/tmp/claude-1000/s/421863352064/scratchpad/tau_vs_rate.png', dpi=200)
    plt.close(fig)
    # Fig 2: mA-F1 frontier. kappa path of TCT + offset sweep of C3, other configs as points
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    c3 = np.asarray(res['frontier']['C3'])
    ax.plot(c3[:, 1] * 100, c3[:, 0] * 100, color='#9c9c9c', lw=1.2, label='C3 + global logit offset')
    kap = [res['mean'][c] for c in ('C8a', 'C8b', 'C8c', 'C8d')]
    ax.plot([k['F1'] * 100 for k in kap], [k['mA'] * 100 for k in kap], color=ORANGE, lw=2, marker='o', ms=4,
            label=r'TCT, $\kappa=0.25\ldots1$')
    nudge = {'C2': (3, 3), 'C3': (-12, -9), 'C6': (-4, 5), 'C5': (-12, -9)}
    for c in ('C0', 'C1', 'C2', 'C3', 'C5', 'C6', 'C7', 'C9'):
        m = res['mean'][c]
        ax.scatter(m['F1'] * 100, m['mA'] * 100, s=14, color=BLUE, zorder=3, edgecolors='white', linewidths=0.5)
        ax.annotate(c, (m['F1'] * 100, m['mA'] * 100), xytext=nudge.get(c, (3, 2)), textcoords='offset points', fontsize=6.5,
                    color='#191919')
    ax.set_xlabel('instance F1 (%)')
    ax.set_ylabel('mA (%)')
    ax.set_xlim(70, 86)
    ax.set_ylim(72, 86)
    ax.grid(color=GRID, lw=0.5)
    ax.legend(frameon=False, loc='lower left', fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / 'frontier.pdf')
    fig.savefig('/tmp/claude-1000/s/421863352064/scratchpad/frontier.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
