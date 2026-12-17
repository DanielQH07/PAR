"""Gradient-share summary of the GRAD_* runs (train.py --log-grad-rms): per config, the share of squared
logit-gradient that comes from positive labels, first and last epoch, overall and for rare attributes (prior < 5%).

  python analysis/grad_share.py            -> prints a table, writes analysis/grad_share.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

rows = []
for f in sorted(Path('runs/lodo').glob('GRAD_*_s*/*/metrics.json')):
    m = json.load(open(f))
    _, cfg, seed = f.parent.parent.name.split('_')
    acc = json.load(open(f.parent / 'class_accounting.json'))
    pos, neg = np.array(acc['positive'], float), np.array(acc['negative'], float)
    rare = pos / np.maximum(pos + neg, 1) < 0.05
    for tag, h in (('first', m['history'][0]), ('last', m['history'][-1])):
        sp, sn = np.array(h['grad_sq_pos']), np.array(h['grad_sq_neg'])
        rows.append(dict(config=cfg, seed=seed.lstrip('s'), fold=f.parent.name, epoch=tag,
                         pos_share=sp.sum() / (sp.sum() + sn.sum()),
                         pos_share_rare=sp[rare].sum() / max(sp[rare].sum() + sn[rare].sum(), 1e-30),
                         grad_energy=sp.sum() + sn.sum(), H=100 * m['prepare']['raw']['Challenge_Avg']))
df = pd.DataFrame(rows)
df.to_csv('analysis/grad_share.csv', index=False)
print(df.groupby(['config', 'epoch'])[['pos_share', 'pos_share_rare', 'grad_energy', 'H']].agg(['mean', 'count']).round(3).to_string())
