"""Visual + runnable CPU demo of the class-balancing / threshold story (TCT).

  .venv/bin/python analysis/viz_balance.py            # ~10 s on CPU, no GPU needed

Panel A: closed-form tau_eff vs positive weight w (target-weight+LS vs hard-weight).
Panel B: toy run - a 1-D logistic model is actually trained (full-batch LBFGS) with
         4 losses at prior pi = 5%; learned P(y=1|x) curves vs the 0.5 decision line.
Panel C: same toy run - predicted-positive rate measured vs predicted by tau_eff.
Panel D: real UPAR run (seed 605, PETA held-out): rare attributes, true positive rate
         vs predicted-positive rate for C4 (target-weight) and C5 (hard-weight).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'TCT_IJCAI27' / 'report' / 'figs'
EPS = 0.1
PI = 0.025
MU = 1.5          # x|y=1 ~ N(MU,1), x|y=0 ~ N(0,1)
N = 200_000

BLUE, ORANGE, AQUA, YELLOW, GREY = '#257de0', '#f47230', '#00b894', '#f2a600', '#8a8a8a'
TXT, TXT2 = '#191919', '#666666'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': '#bbbbbb',
                     'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})


def tau_target(w, eps=EPS):
    return (1 / (1 + w) - eps / 2) / (1 - eps)


def tau_hard(w):
    return 1 / (1 + w)


def loss_fn(kind, z, y, w):
    t = y * (1 - EPS) + EPS / 2 if kind != 'bce' else y
    if kind == 'bce':
        return F.binary_cross_entropy_with_logits(z, y)
    if kind == 'target':   # PyTorch pos_weight applied to the smoothed target (legacy)
        return F.binary_cross_entropy_with_logits(z, t, pos_weight=torch.tensor(w))
    # hard weight: weight chosen by the HARD label, multiplies the whole loss term
    return (F.binary_cross_entropy_with_logits(z, t, reduction='none') * torch.where(y > 0.5, w, 1.0)).mean()


def train_toy(kind, w, x, y):
    a = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=1, max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        l = loss_fn(kind, a * x + b, y, w)
        l.backward()
        return l
    opt.step(closure)
    return a.item(), b.item()


def predicted_rate(tau):
    """P(posterior > tau) for the Gaussian toy, analytically."""
    if tau <= 0:
        return 1.0
    if tau >= 1:
        return 0.0
    # posterior logit = MU*x - MU^2/2 + log(PI/(1-PI)) > logit(tau)
    xs = (np.log(tau / (1 - tau)) - np.log(PI / (1 - PI)) + MU ** 2 / 2) / MU
    return PI * norm.sf(xs - MU) + (1 - PI) * norm.sf(xs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    y = (torch.rand(N) < PI).float()
    x = torch.randn(N) + MU * y

    w_prior = (1 - PI) / PI                       # 39 → "full" re-weighting, tau = pi
    tau_tct = PI ** 0.5 * 0.5 ** 0.5             # TCT kappa = 0.5
    w_tct = (1 - tau_tct) / tau_tct
    runs = [  # label, kind, w, colour, theoretical tau_eff
        ('BCE thường (C0)', 'bce', 1.0, GREY, 0.5),
        (f'target-weight + LS, w={w_prior:.0f} (lỗi)', 'target', w_prior, ORANGE, tau_target(w_prior)),
        (f'hard-weight + LS, w={w_prior:.0f} (τ=π)', 'hard', w_prior, BLUE, tau_hard(w_prior)),
        (f'TCT κ=0.5, w={w_tct:.1f}', 'hard', w_tct, AQUA, tau_tct),
    ]
    res = []
    for lab, kind, w, col, tau in runs:
        a, b = train_toy(kind, w, x, y)
        rate = float(((a * x + b) > 0).float().mean())
        res.append((lab, kind, w, col, tau, a, b, rate, predicted_rate(tau)))
        print(f'{lab:40s} tau_eff={tau:+.4f}  measured pos-rate={rate:.4f}  predicted={predicted_rate(tau):.4f}')

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle('Class re-weighting = dịch ngưỡng quyết định: công thức, chạy thử, và dữ liệu thật',
                 fontsize=14, color=TXT, x=0.01, ha='left', fontweight='bold')

    # ---- A: closed form
    A = ax[0, 0]
    w = np.logspace(0, 2.3, 400)
    A.axhspan(-0.12, 0, color='#fde3d6', zorder=0)
    A.text(1.05, -0.065, 'τ_eff ≤ 0  →  flood: dự đoán positive cho MỌI ảnh', color='#b4441a', fontsize=9)
    A.plot(w, tau_target(w), color=ORANGE, lw=2, label='target-weight + LS (pos_weight × nhãn smooth)')
    A.plot(w, tau_hard(w), color=BLUE, lw=2, label='hard-weight + LS (cách sửa)')
    A.axvline(2 / EPS - 1, color=ORANGE, lw=1, ls=':')
    A.annotate('w = 2/ε − 1 = 19', (19, 0.25), xytext=(24, 0.32), color=TXT2, fontsize=9,
               arrowprops=dict(arrowstyle='-', color=TXT2, lw=0.8))
    A.axhline(0, color='#999999', lw=0.8)
    A.set_xscale('log')
    A.set_ylim(-0.12, 0.55)
    A.set_xlabel('trọng số positive w (log)')
    A.set_ylabel('ngưỡng hiệu dụng τ_eff trên P(y=1|x)')
    A.set_title('A. Công thức đóng (ε = 0.1)', loc='left', color=TXT)
    A.legend(frameon=False, fontsize=9, loc='upper right')

    # ---- B: toy learned curves
    B = ax[0, 1]
    xs = np.linspace(-3, 5, 400)
    post = 1 / (1 + np.exp(-(MU * xs - MU ** 2 / 2 + np.log(PI / (1 - PI)))))
    B.plot(xs, post, color='#bbbbbb', lw=4, label='posterior thật P(y=1|x)', zorder=1)
    for lab, kind, w_, col, tau, a, b, rate, pr in res:
        B.plot(xs, 1 / (1 + np.exp(-(a * xs + b))), color=col, lw=2, label=lab, zorder=2)
        if 0 < tau < 1:
            xd = -b / a
            B.plot([xd], [0.5], 'o', ms=8, color=col, mec='white', mew=2, zorder=3)
    B.axhline(0.5, color=TXT2, lw=1, ls='--')
    B.text(-2.9, 0.52, 'ngưỡng suy luận 0.5', color=TXT2, fontsize=9)
    B.text(-2.9, 0.90, 'target-weight: kể cả ảnh negative chắc chắn\ncũng ra p ≈ 0.67 > 0.5', color='#b4441a', fontsize=9)
    B.set_xlabel('feature x (toy 1-D, π = 2.5%)')
    B.set_ylabel('xác suất mô hình học được')
    B.set_title('B. Chạy thử: train thật 4 loss (logistic, 200k mẫu)', loc='left', color=TXT)
    B.legend(frameon=False, fontsize=8.5, loc='lower right')
    B.set_ylim(-0.02, 1.02)

    # ---- C: measured vs predicted rate
    C = ax[1, 0]
    labs = [r[0].split(',')[0] for r in res]
    yy = np.arange(len(res))[::-1]
    C.barh(yy, [r[7] for r in res], height=0.5, color=[r[3] for r in res])
    C.plot([r[8] for r in res], yy, 'D', color=TXT, ms=7, mec='white', mew=1.5, label='dự đoán từ τ_eff (trước khi train)')
    for yi, r in zip(yy, res):
        C.text(max(r[7], r[8]) + 0.03, yi, f'{100 * r[7]:.1f}%  (τ_eff = {r[4]:+.3f})', va='center', fontsize=9, color=TXT)
    C.axvline(PI, color=TXT2, lw=1, ls=':')
    C.text(PI + 0.01, -0.62, '← tỉ lệ positive thật 2.5%', color=TXT2, fontsize=9)
    C.set_yticks(yy, labs)
    C.set_xlim(0, 1.35)
    C.set_ylim(-0.75, len(res) - 0.5)
    C.set_xlabel('tỉ lệ ảnh bị dự đoán positive (cột = đo được sau khi train)')
    C.set_title('C. Chạy thử: đo được khớp với công thức', loc='left', color=TXT)
    C.legend(frameon=False, fontsize=9, loc='upper right', bbox_to_anchor=(1.0, 0.93))

    # ---- D: real data
    D = ax[1, 1]
    names = next(iter(open(ROOT / 'ann/train/gt.csv'))).strip().split(',')[1:]
    flood = json.load(open(ROOT / 'analysis/paper_numbers_s605.json'))['h1']['C4/PETA']['predicted']
    z4 = np.load(ROOT / 'runs/lodo/G1_C4_s605/PETA/probe.npz')
    z5 = np.load(ROOT / 'runs/lodo/G1_C5_s605/PETA/probe.npz')
    idx = [names.index(n) for n in flood]
    true = z4['labels'][:, idx].mean(0)
    r4 = (z4['logits'][:, idx] > 0).mean(0)
    r5 = (z5['logits'][:, idx] > 0).mean(0)
    order = np.argsort(true)
    yy = np.arange(len(idx))
    for k, j in enumerate(order):
        D.plot([true[j], r4[j]], [k, k], color='#eeeeee', lw=6, solid_capstyle='round', zorder=0)
    D.plot(true[order], yy, 'o', color=TXT, ms=8, mec='white', mew=1.5, label='tỉ lệ positive thật')
    D.plot(r5[order], yy, 'o', color=BLUE, ms=8, mec='white', mew=1.5, label='C5 hard-weight (dự đoán)')
    D.plot(r4[order], yy, 'o', color=ORANGE, ms=8, mec='white', mew=1.5, label='C4 target-weight (dự đoán)')
    D.set_yticks(yy, [flood[j].replace('LowerBody-Color-', 'Lower-').replace('UpperBody-Color-', 'Upper-')
                      .replace('Accessory-', '').replace('Hair-Length-', 'Hair-') for j in order], fontsize=8.5)
    D.set_xlabel('tỉ lệ ảnh positive trên PETA held-out', labelpad=2)
    D.set_title('D. Dữ liệu thật (seed 605, held-out PETA): các thuộc tính\n    công thức báo trước sẽ flood ở C4', loc='left', color=TXT)
    D.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(0.45, -0.13), ncol=3, handletextpad=0.2, columnspacing=1.0)
    D.set_xlim(-0.02, 1.02)

    fig.text(0.01, 0.005, 'Panel B, C: dữ liệu MÔ PHỎNG (toy Gaussian 1-D, train thật bằng PyTorch trên CPU). '
             'Panel D: logit thật từ runs/lodo/G1_C4|C5_s605/PETA/probe.npz. Script: PAR/analysis/viz_balance.py',
             fontsize=8, color=TXT2)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'balance_visual.{ext}', dpi=160)
    print('saved', OUT / 'balance_visual.png')


if __name__ == '__main__':
    main()
