"""Figures for the report/paper (direction a): threshold collapse and flood prediction, three seeds."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
BLUE, ORANGE, INK, SUB, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'text.color': INK, 'axes.edgecolor': GRID, 'axes.labelcolor': SUB,
                     'xtick.color': SUB, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
NAME = {'C0': 'C0 BCE', 'C1': 'C1 target-weight q=.5', 'C2': 'C2 hard q=.5', 'C3': 'C3 hard q=.5, no LS', 'C4': 'C4 target-weight q=.75',
        'C5': 'C5 hard q=.75', 'C6': 'C6 hard q=1', 'C7': 'C7 CAPS', 'C8a': 'C8a TCT κ=.25', 'C8b': 'C8b TCT κ=.5', 'C8c': 'C8c TCT κ=.75',
        'C8d': 'C8d TCT κ=1', 'C9': 'C9 logit adjustment', 'C11a': 'C11a TCT-sym', 'C12all': 'C12all match-CAPS', 'C13': 'C13 Jia weights'}
outs = [Path(o) for o in sys.argv[1:]]
def save(f, n):
    for o in outs:
        f.savefig(o / f'{n}.pdf', bbox_inches='tight'); f.savefig(o / f'{n}.png', dpi=200, bbox_inches='tight')

t = pd.read_csv('analysis/summary_3seeds.csv', index_col=0).loc[list(NAME)].sort_values('H')
fig, ax = plt.subplots(figsize=(4.6, 4.1))
y = np.arange(len(t))
ax.hlines(y, t.H, t.attr_val, color='#cccccc', lw=1.5, zorder=1)
ax.scatter(t.H, y, s=34, color=ORANGE, edgecolor='white', lw=1, zorder=3, label='Fixed threshold 0.5')
ax.scatter(t.attr_val, y, s=34, color=BLUE, edgecolor='white', lw=1, zorder=2, label='Per-attribute thresholds (source val)')
ax.set_yticks(y, [NAME[i] for i in t.index]); ax.tick_params(length=0)
for c in ('C4', 'C0', 'C7'):
    i = list(t.index).index(c); ax.annotate(f'{t.H[c]:.1f}', (t.H[c], i), textcoords='offset points', xytext=(0, 6), ha='center', color=SUB, fontsize=7)
ax.set_xlabel('H on the held-out domain (%), mean of 3 folds × 3 seeds'); ax.grid(axis='x', color=GRID, lw=.6); ax.set_axisbelow(True)
ax.legend(loc='upper center', bbox_to_anchor=(.35, 1.09), ncol=2, frameon=False, fontsize=7, handletextpad=.2)
save(fig, 'threshold_collapse')

d = pd.read_csv('analysis/flood_3seeds.csv')
fig, ax = plt.subplots(figsize=(4.6, 3.1))
ax.axvspan(-.06, 0, color='#f2f2f2', zorder=0)
for c, col, lab in (('C4', ORANGE, 'C4: weight on smoothed target'), ('C5', BLUE, 'C5: same weight on hard label')):
    g = d[d.config == c]; ax.scatter(g.tau, g.rate * 100, s=14, color=col, alpha=.75, edgecolor='white', lw=.4, label=lab)
ax.set_xlim(-.05, .6); ax.set_ylim(-2, 104); ax.axhline(90, color=SUB, lw=.7, ls=(0, (4, 3)))
ax.text(.2, 91.5, 'flood criterion (90%)', ha='left', fontsize=7, color=SUB); ax.text(-.045, 45, r'$\tau_{eff}\leq 0$', fontsize=7, color=SUB, rotation=90, va='center')
ax.set_xlabel(r'Effective threshold $\tau_{eff}$, computed from label counts before training'); ax.set_ylabel('Held-out images predicted positive (%)')
ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True); ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.13), ncol=2, frameon=False, fontsize=7)
save(fig, 'flood_3seeds')
