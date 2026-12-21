"""Group-A analyses on saved logits (no training).

  robust   : spread statistics of H across configs per threshold strategy (D1 3-seed set; E9 seed 605)
  iidood   : Kendall(rank @0.5, rank after per-attribute tuning) on an IID split of source-val vs the held-out domain
  gradconc : logit-level gradient concentration (top-k energy share, ESS) on source-val, C7 / C16 / C12all
"""
import itertools as it
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis')]
import threshold_audit as ta  # noqa: E402
from matched_threshold import coef_of  # noqa: E402

COLS = ['fixed', 'glob_val', 'matched_bce', 'matched_caps', 'attr_val', 'attr_oracle']


def rundir(c, s, f):
    return ROOT / (f'runs/lodo/{c}_s{s}/{f}' if '_' in c else f'runs/lodo/G1_{c}_s{s}/{f}')


def table():
    m = pd.read_csv(ROOT / 'analysis/matched_threshold.csv', dtype={'seed': str})
    p = pd.read_csv(ROOT / 'analysis/posthoc_all.csv', dtype={'seed': str})
    p = p[(p.protocol == 'G1') & ~p.config.str.match(r'(BB|CRT|GRADX?|EXT)_')]
    a = pd.concat([p[['config', 'seed', 'fold', 'strategy', 'H']], m[['config', 'seed', 'fold', 'strategy', 'H']]])
    a['H'] *= 100
    return a


def spread(v):
    v = np.asarray(v)
    pg = [abs(x - y) for x, y in it.combinations(v, 2)]
    return dict(n=len(v), range=v.max() - v.min(), sd=v.std(ddof=1),
                iqr=np.subtract(*np.percentile(v, [75, 25])), median_pair=np.median(pg))


def robust():
    a = table()
    out = []
    sets = {'D1': a[~a.config.str.startswith('E9L_') & a.seed.isin(['605', '606', '607'])],
            'E9_s605': a[a.config.str.startswith('E9L_') & a.seed.eq('605')]}
    for name, b in sets.items():
        cnt = b[b.strategy == 'fixed'].groupby('config').size()
        full = cnt[cnt == cnt.max()].index
        g = b[b.config.isin(full)].groupby(['config', 'strategy']).H.mean().unstack()[COLS].dropna()
        g.round(2).to_csv(ROOT / f'analysis/groupA_means_{name}.csv')
        for drop in ([], [c for c in g.index if c.endswith('C4')]):
            gg = g.drop(drop)
            pairs = list(it.combinations(gg.index, 2))
            shrink = np.mean([abs(gg.attr_val[x] - gg.attr_val[y]) < abs(gg.fixed[x] - gg.fixed[y]) for x, y in pairs])
            shrink_m = np.mean([abs(gg.matched_caps[x] - gg.matched_caps[y]) < abs(gg.fixed[x] - gg.fixed[y])
                                for x, y in pairs])
            for col in COLS:
                out.append(dict(set=name, without_C4=bool(drop), strategy=col, **spread(gg[col]),
                                pairs_shrink_attr=shrink, pairs_shrink_matched=shrink_m))
    df = pd.DataFrame(out)
    df.to_csv(ROOT / 'analysis/groupA_robust.csv', index=False)
    print(df.round(3).to_string())


def iid_one(job):
    c, s, f = job
    d = rundir(c, s, f)
    v, h = np.load(d / 'probe_val.npz'), np.load(d / 'probe.npz')
    z, y, dom = v['logits'], v['labels'], v['domains']
    rng = np.random.default_rng(2027)
    a = np.zeros(len(y), bool)
    for dd in np.unique(dom):  # half of every source domain for tuning, the rest is the IID test
        i = np.flatnonzero(dom == dd)
        a[rng.choice(i, len(i) // 2, replace=False)] = True
    n = z.shape[1]
    tun = ta.make(z[a], y[a], dom[a])
    iid = ta.make(z[~a], y[~a], dom[~a])
    thr = ta.coordinate_ascent(tun, n)
    return dict(config=c, seed=s, fold=f,
                iid_fixed=100 * ta.mean_h(iid, np.zeros(n)), iid_tuned=100 * ta.mean_h(iid, thr),
                ood_fixed=100 * ta.heldout(h['logits'], h['labels'], f, np.zeros(n))[0],
                ood_tuned=100 * ta.heldout(h['logits'], h['labels'], f, thr)[0])


def iidood(procs=12):
    man = pd.read_csv(ROOT / 'analysis/posthoc_manifest.csv', dtype={'seed': str})
    man = man[(man.status == 'ok') & man.protocol.eq('G1') & ~man.config.str.match(r'(BB|CRT|GRADX?|EXT|E9L)_')]
    cnt = man.groupby('config').size()
    man = man[man.config.isin(cnt[cnt == 9].index)]
    jobs = list(zip(man.config, man.seed, man.fold))
    with Pool(procs) as pool:
        rows = pool.map(iid_one, jobs)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / 'analysis/groupA_iidood.csv', index=False)
    g = df.groupby('config').mean(numeric_only=True)
    res = []
    for drop in (False, True):
        gg = g.drop(index=['C4']) if drop else g
        for dom in ('iid', 'ood'):
            k = kendalltau(gg[f'{dom}_fixed'], gg[f'{dom}_tuned'])
            res.append(dict(without_C4=drop, split=dom, n=len(gg), kendall=k.statistic, p=k.pvalue,
                            range_fixed=np.ptp(gg[f'{dom}_fixed']), range_tuned=np.ptp(gg[f'{dom}_tuned'])))
    print(g.round(2).sort_values('ood_tuned', ascending=False).to_string())
    print(pd.DataFrame(res).round(3).to_string())


def conc(g2):
    """top-1/5/10 % energy share and ESS/N of a vector of squared gradients."""
    s = np.sort(g2)[::-1]
    tot = s.sum()
    if tot <= 0:
        return [np.nan] * 4
    n = len(s)
    top = [s[:max(1, int(np.ceil(q * n)))].sum() / tot for q in (0.01, 0.05, 0.10)]
    return top + [tot ** 2 / (s ** 2).sum() / n]


def gradconc():
    rows = []
    for c, s, f in it.product(('C7', 'C16', 'C12all'), ('605', '606', '607'), ta.FOLDS):
        d = rundir(c, s, f)
        m = json.load(open(d / 'metrics.json'))
        (A1, B1, A0, B0), _ = coef_of(m)
        prior = np.array(m['tct']['prior'])
        v = np.load(d / 'probe_val.npz')
        p = 1 / (1 + np.exp(-v['logits'].astype(np.float64)))
        y = v['labels']
        for j, name in enumerate(m['tct']['attribute_names']):
            pos = y[:, j] == 1
            if pos.sum() < 2:
                continue
            # d loss / d z = (A + B) p - A for the label of each image
            g = np.where(pos, (A1[j] + B1[j]) * p[:, j] - A1[j], (A0[j] + B0[j]) * p[:, j] - A0[j])
            g2 = g ** 2
            t1, t5, t10, ess = conc(g2)
            rows.append(dict(config=c, seed=s, fold=f, attribute=name, prior=prior[j], rare=prior[j] < 0.05,
                             pos_share=g2[pos].sum() / g2.sum(), top1=t1, top5=t5, top10=t10, ess_frac=ess,
                             ess_pos=conc(g2[pos])[3]))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / 'analysis/groupA_gradconc.csv', index=False)
    print(df.groupby(['config', 'rare'])[['pos_share', 'top1', 'top5', 'top10', 'ess_frac', 'ess_pos']]
          .mean().round(3).to_string())
    # link to rare-label AP gap (C7 - C12all) per attribute/seed/fold
    w = pd.read_csv(ROOT / 'analysis/weights_audit.csv', dtype={'seed': str})
    piv = df.pivot_table(index=['seed', 'fold', 'attribute'], columns='config', values=['top1', 'ess_frac'])
    piv.columns = [f'{a}_{b}' for a, b in piv.columns]
    j = w.merge(piv.reset_index(), on=['seed', 'fold', 'attribute'])
    j['d_top1'] = j.top1_C12all - j.top1_C7
    j['d_ess'] = j.ess_frac_C7 - j.ess_frac_C12all
    from scipy.stats import spearmanr
    for col in ('d_top1', 'd_ess'):
        k = j[['dAP_C12all', col]].dropna()
        r = spearmanr(k.dAP_C12all, k[col])
        print(f'Spearman(dAP C7-C12all, {col}) = {r.statistic:.3f} p={r.pvalue:.2g} n={len(k)}')
    r = j[j.prior < 0.05][['dAP_C12all', 'd_top1']].dropna()
    print('rare only:', spearmanr(r.dAP_C12all, r.d_top1))


if __name__ == '__main__':
    {'robust': robust, 'iidood': iidood, 'gradconc': gradconc}[sys.argv[1]]()
