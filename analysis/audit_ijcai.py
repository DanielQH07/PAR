"""CPU-only audit for the IJCAI pack (parts A and B of GIAO_VIEC_CLAUDE_IJCAI_2026-12-20.md).

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python analysis/audit_ijcai.py {runs,tables,theory,mimic,flood} [--procs 5]

Reads runs/ and analysis/*.csv, never writes them. Outputs go to analysis/audit_ijcai/ only.
Snapshot = the 432 keys of analysis/posthoc_manifest.csv (before E9 C0/C1/C4 seed 606).
Scores are recomputed here from the probes with an implementation independent of threshold_audit.py.
"""
import argparse
import csv
import hashlib
import itertools as it
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / 'src'), str(R / 'analysis')]
OUT = R / 'analysis/audit_ijcai'
FOLDS = ('Market1501', 'PA100k', 'PETA')
EPS = 1e-20
CSVS = {'G1': ('ann/train/gt.csv', 'ann/val/gt.csv'), 'L1': ('ann_loo/train/gt.csv', 'ann_loo/{held}/val/gt.csv')}


def rundir(p, c, s, f):
    return R / (f'runs/lodo/{c}_s{s}/{f}' if '_' in c else f'runs/lodo/{p}_{c}_s{s}/{f}')


def score(z, y, t):
    """H, mA, instance F1 of one domain; labels without a positive in the domain are not scored."""
    y = y > 0
    v = y.any(0)
    p, y = (z > t)[:, v], y[:, v]
    tpr = (p & y).sum(0) / y.sum(0)
    tnr = (~p & ~y).sum(0) / np.maximum((~y).sum(0), EPS)
    ma = ((tpr + tnr) / 2).mean()
    i = (p & y).sum(1)
    pr, rc = np.mean(i / np.maximum(p.sum(1), EPS)), np.mean(i / np.maximum(y.sum(1), EPS))
    f1 = 2 * pr * rc / max(pr + rc, EPS)
    return 2 * ma * f1 / max(ma + f1, EPS), ma, f1


def read_csv(path):
    rows = list(csv.reader(open(R / path)))
    return rows[0][1:], np.array([r[0].split('/')[0] for r in rows[1:]]), np.array([[float(x) for x in r[1:]] for r in rows[1:]])


REF = {}


def _init(ref):
    REF.update(ref)


def one(job):
    import threshold_audit as ta
    p, c, s, f = job
    d = rundir(p, c, s, f)
    names, yh, dv, yv, tr_pos = REF[p, f]
    row = dict(protocol=p, config=c, seed=s, fold=f)
    m = json.load(open(d / 'metrics.json'))
    h, v = np.load(d / 'probe.npz'), np.load(d / 'probe_val.npz')
    bad = []
    if m['tct']['attribute_names'] != names: bad.append('names')
    if not np.array_equal(h['labels'], yh): bad.append('held labels')
    if not (np.array_equal(v['labels'], yv) and np.array_equal(v['domains'], dv)): bad.append('val labels')
    if not (np.isfinite(h['logits']).all() and np.isfinite(v['logits']).all()): bad.append('non-finite')
    if m['seed'] != int(s) or m['held_out_domain'] != f: bad.append('seed/fold in metrics')
    z = h['logits']
    H, mA, F = score(z, yh, 0.0)
    vs = ta.make(v['logits'], yv, dv)
    thr = ta.coordinate_ascent(vs, z.shape[1])
    Ht, mAt, Ft = score(z, yh, thr)
    noval = np.all([yv[dv == x].sum(0) == 0 for x in set(dv)], axis=0)   # never scored on source-val -> all thresholds tie
    thr0 = np.where(noval, 0.0, thr)
    H0 = score(z, yh, thr0)[0]
    scored = yh.sum(0) > 0
    hist = m['history']
    t = [max((d / n).stat().st_mtime for n in ('metrics.json',)), (d / 'probe.npz').stat().st_mtime, (d / 'probe_val.npz').stat().st_mtime]
    row.update(status='ok' if not bad else 'bad', note=';'.join(bad), n_held=len(yh), n_val=len(yv), n_scored=int(scored.sum()),
               H_fixed=100 * H, mA_fixed=100 * mA, F1_fixed=100 * F, H_attr=100 * Ht, mA_attr=100 * mAt, F1_attr=100 * Ft,
               n_tie_labels=int(noval.sum()), n_tie_at_minus4=int((thr[noval] == -4).sum()), n_tie_scored=int((noval & scored).sum()),
               n_nosource_train=int((tr_pos == 0).sum()), H_attr_tie0=100 * H0, d_tie0=100 * (H0 - Ht),
               train_images=m['train_images'], ft_samples=m['ft_samples'], exact_samples=m['exact_samples'], batch=m['batch_size'],
               lp_epochs=m['lp_epochs'], ft_epochs=m['epochs'], n_history=len(hist), best_epoch=m['best_epoch'], ema=m['ema'],
               train_on_val=m['train_on_val'], heldout_every_epoch=m['heldout_every_epoch'],
               min_train_images_seen=m['epochs'] * (m['train_images'] // m['batch_size']) * m['batch_size'],
               finished=pd.Timestamp(t[0], unit='s', tz='Asia/Ho_Chi_Minh').strftime('%F %T'),
               probe_before_metrics=bool(t[1] <= t[0] + 1 and t[2] <= t[0] + 1))
    return row


def runs(procs):
    OUT.mkdir(exist_ok=True)
    git = lambda *a: subprocess.run(['git', '-C', str(R), *a], capture_output=True, text=True).stdout
    snap = [f'HEAD {git("rev-parse", "HEAD").strip()}', git('status', '--short'), git('diff', '--stat')]
    for q in ('posthoc_manifest', 'posthoc_all', 'matched_threshold', 'ext_losses', 'ext_direct', 'groupB_ap', 'weights_audit'):
        snap.append(f'{hashlib.sha256((R / f"analysis/{q}.csv").read_bytes()).hexdigest()}  analysis/{q}.csv')
    (OUT / 'snapshot.txt').write_text('\n'.join(snap) + '\n')
    man = pd.read_csv(R / 'analysis/posthoc_manifest.csv', dtype={'seed': str})
    assert len(man) == 432 and not man.duplicated(['protocol', 'config', 'seed', 'fold']).any(), len(man)
    for p, (tr, va) in CSVS.items():
        names, dom, lab = read_csv(tr)
        for f in FOLDS:
            _, dv, yv = read_csv(va.format(held=f))
            REF[p, f] = (names, yv[dv == f], dv[dv != f], yv[dv != f], lab[dom != f].sum(0))
    with Pool(procs, _init, (REF,)) as pool:  # forkserver: hand the reference labels to the workers
        df = pd.DataFrame(pool.map(one, list(man[['protocol', 'config', 'seed', 'fold']].itertuples(index=False, name=None)), chunksize=4))
    old = pd.read_csv(R / 'analysis/posthoc_all.csv', dtype={'seed': str})
    w = old.pivot_table(index=['protocol', 'config', 'seed', 'fold'], columns='strategy', values='H').mul(100).reset_index()
    df = df.merge(w[['protocol', 'config', 'seed', 'fold', 'fixed', 'attr_val']], on=['protocol', 'config', 'seed', 'fold'], how='left')
    df['err_fixed'], df['err_attr'] = (df.H_fixed - df.fixed).abs(), (df.H_attr - df.attr_val).abs()
    df.drop(columns=['fixed', 'attr_val']).to_csv(OUT / 'per_run.csv', index=False)
    fam = np.where(df.protocol == 'L1', 'D1-L', df.config.str.extract(r'^(BB|CRT|E9L|GRADX|GRAD)_')[0].fillna('D1'))
    print('families', pd.Series(fam).value_counts().to_dict(), 'status', df.status.value_counts().to_dict())
    print('max |H - stored|: fixed %.2g, tuned %.2g; missing in posthoc_all %d' % (df.err_fixed.max(), df.err_attr.max(), df.err_fixed.isna().sum()))
    print('probe older than metrics:', df.probe_before_metrics.all(), '| heldout_every_epoch', df.heldout_every_epoch.unique(), '| train_on_val', df.train_on_val.unique())
    print(df.groupby(['protocol', 'fold'])[['n_scored', 'n_tie_labels', 'n_tie_at_minus4', 'n_tie_scored', 'n_nosource_train']].agg(['min', 'max']).to_string())
    print('tie->0 sensitivity dH: mean %.4f min %.4f max %.4f' % (df.d_tie0.mean(), df.d_tie0.min(), df.d_tie0.max()))
    print(df.assign(fam=fam).groupby(['fam', 'fold']).agg(train=('train_images', 'first'), ntrain=('train_images', 'nunique'), ft=('ft_samples', 'first'), exact=('exact_samples', 'first'), batch=('batch', 'first'), lp=('lp_epochs', 'first'), ft_ep=('ft_epochs', 'first'), n_ep=('ft_epochs', 'nunique'), hist=('n_history', 'first'), ema=('ema', 'first')).to_string())
    print('selected epoch (D1):', df[fam == 'D1'].groupby('fold').best_epoch.value_counts().to_dict())
    x = df[df.config.isin(['EXT_CASL', 'C8d']) & (df.fold == 'PA100k')]
    print(x[['config', 'seed', 'status', 'finished', 'probe_before_metrics', 'H_fixed']].to_string())


def spread(g, cols):
    return {c: g[c].max() - g[c].min() for c in cols}


def tables():
    from scipy.stats import kendalltau
    a = pd.read_csv(OUT / 'per_run.csv', dtype={'seed': str})
    key = ['config', 'seed', 'fold']
    a = a[a.protocol == 'G1']
    d = a[key + ['H_fixed', 'H_attr', 'H_attr_tie0']].rename(columns={'H_fixed': 'fixed', 'H_attr': 'tuned', 'H_attr_tie0': 'tuned_tie0'})
    m = pd.read_csv(R / 'analysis/matched_threshold.csv', dtype={'seed': str})
    m = m[m.strategy == 'matched_caps'][key + ['H']].assign(H=lambda x: 100 * x.H)
    e = pd.read_csv(R / 'analysis/ext_losses.csv', dtype={'seed': str})
    e = e[e.config.str.startswith('EXT_') & (e.strategy == 'matched_caps')][key + ['H']]
    m = pd.concat([m, e]).rename(columns={'H': 'matched'})
    assert not m.duplicated(key).any()
    d = d.merge(m, on=key, how='left')
    d = d[~d.config.str.match(r'(BB|CRT|GRADX?)_')]
    seed = d.groupby(['config', 'seed']).mean(numeric_only=True)        # folds first
    n = d.groupby(['config', 'seed']).size()
    assert (n == 3).all()
    g, ns = seed.groupby('config').mean(), seed.groupby('config').size()  # then seeds
    d1 = g[~g.index.str.startswith('E9L_')]
    s605 = seed.xs('605', level='seed')
    e9 = s605[s605.index.isin([f'E9L_{c}' for c in ('C0', 'C1', 'C4', 'C5', 'C7', 'C16')])]
    wm = d1.dropna(subset=['matched'])
    orig = d1[~d1.index.str.startswith('EXT_') & ~d1.index.isin(['C16', 'C17'])]
    full = d1[ns.reindex(d1.index) == 3]
    sets = {'D1 27': d1, 'D1 26 (no C9)': wm, 'D1 24 (no C9, C1, C4)': wm.drop(['C1', 'C4']), 'D1 original 22': orig,
            'D1 22 without C4': orig.drop('C4'), 'D1 23 full seeds': full, 'D1 19 full seeds, matched, no EXT': full[full.matched.notna() & ~full.index.str.startswith('EXT_')],
            'E9 six, seed 605': e9, 'E9 five, seed 605, no C4': e9.drop('E9L_C4')}
    rows = []
    for k, x in sets.items():
        pr = list(it.combinations(x.index, 2))
        gap = lambda c: np.array([abs(x[c][i] - x[c][j]) for i, j in pr])
        r = dict(set=k, n=len(x), **{f'range_{c}': v for c, v in spread(x, ['fixed', 'matched', 'tuned', 'tuned_tie0']).items()},
                 sd_fixed=x.fixed.std(), sd_tuned=x.tuned.std(), pairs=len(pr), shrink_tuned=int((gap('tuned') < gap('fixed')).sum()),
                 kendall=kendalltau(x.fixed, x.tuned).statistic, kendall_p=kendalltau(x.fixed, x.tuned).pvalue)
        if x.matched.notna().all():
            r['shrink_matched'] = int((gap('matched') < gap('fixed')).sum()); r['sd_matched'] = x.matched.std()
        else:
            r['range_matched'] = np.nan
        rows.append(r)
    co = pd.read_csv(R / 'runs/coco_e8/audit.csv').groupby(['config', 'strategy']).H.mean().unstack()
    rows.append(dict(set='COCO frozen, 12 configs x 5 seeds', n=len(co), range_fixed=np.ptp(co.fixed), range_tuned=np.ptp(co.attr_val), kendall=kendalltau(co.fixed, co.attr_val).statistic))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / 'summary_ranges.csv', index=False)
    out = d1.assign(seeds=ns).round(4); out.to_csv(OUT / 'per_config_D1.csv')
    seed.round(4).to_csv(OUT / 'per_seed.csv')
    pd.set_option('display.width', 250)
    print(t.round(3).to_string())
    print('22 original:', list(orig.index)); print('seeds != 3:', ns[ns != 3].to_dict())
    # equal-threshold controls on matched keys only
    rows = []
    for pre, base in (('', 'D1'), ('BB_', 'retrained'), ('CRT_', 'cRT'), ('E9L_', 'DINOv3-L')):
        q = a[a.config.isin([pre + c for c in ('C7', 'C16', 'C12all', 'C17')])].set_index(key)
        for x, y in (('C7', 'C12all'), ('C16', 'C12all'), ('C7', 'C16'), ('C17', 'C12all')):
            if pre + x not in q.index.get_level_values(0):
                continue
            for c in ('H_fixed', 'H_attr'):
                dd = (q.loc[pre + x][c] - q.loc[pre + y][c]).dropna()
                rows.append(dict(set=base, pair=f'{x}-{y}', metric=c, mean=dd.mean(), wins=f'{(dd > 0).sum()}/{len(dd)}', by_seed=' '.join(f'{v:+.2f}' for v in dd.groupby('seed').mean())))
    c = pd.DataFrame(rows); c.to_csv(OUT / 'equal_threshold_pairs.csv', index=False); print(c.round(3).to_string())
    ft = pd.read_csv(R / 'runs/coco_e8/audit_logits_ft.csv'); print(ft.groupby(['config', 'strategy']).H.agg(['mean', 'count']).unstack().round(2).to_string())


def theory():
    import torch
    import tct
    import ext_losses as ex
    F = torch.nn.functional
    z = torch.tensor(sorted([-20., -8, -3, -1, -.5, 0, .5, 1, 3, 8, 20] + [float(np.log(p / (1 - p))) for p in (.0499, .05, .0501, .4999, .5001)]), dtype=torch.float64)

    def grad(f, y):
        x = z.clone().requires_grad_()
        f(x, torch.full_like(x, y)).sum().backward()
        return x.grad.numpy()

    def asl(l, y):  # train.py, --loss-control asl
        p = l.sigmoid(); neg = (1 - p + .05).clamp(max=1); pt = torch.where(y > .5, p, neg)
        return -pt.clamp_min(1e-8).log() * (1 - pt.detach()).pow(4 - 3 * y)

    def foc(l, y):
        q = torch.where(y > .5, l.sigmoid(), (-l).sigmoid())
        return F.binary_cross_entropy_with_logits(l, y, reduction='none') * (1 - q).detach().pow(2)

    spa = lambda l, y: torch.where(y > .5, F.softplus(-l), F.softplus(3 * (l - 1)) / 5)
    zz = z.numpy(); p = 1 / (1 + np.exp(-zz)); sg = lambda x: 1 / (1 + np.exp(-x))
    cf = {'ASL': (asl, np.clip(p - .05, 0, None) ** 4 * p * (1 - p) / np.minimum(1 - p + .05, 1), -(1 - p) ** 2),
          'FOCAL': (foc, p ** 3, -(1 - p) ** 3), 'SPA': (spa, .6 * sg(3 * (zz - 1)), -(1 - p))}
    rows = []
    for k, (f, n, q) in cf.items():
        live = p > 1e-8 if k == 'ASL' else np.ones(len(p), bool)  # train.py clamps pt at 1e-8 before the log: zero positive gradient below z = -18.4
        e = max(np.abs(grad(f, 0.) - n).max(), np.abs(grad(f, 1.) - q)[live].max())
        eta = ex.ETA[k]
        i = np.argmin(np.abs(ex.Z))
        rows.append(dict(loss=k, max_grad_error=e, eta_at_output_half=float(np.interp(0, ex.Z, eta)), monotone=bool((np.diff(eta) >= -1e-12).all()),
                         flat_points=int((np.diff(eta) <= 0).sum()), flat_z_max=float(ex.Z[1:][np.diff(eta) <= 0].max()) if (np.diff(eta) <= 0).any() else np.nan))
    # weighted BCE: train.py computes BCEWithLogits with pos_weight on smoothed / capped targets, or a hard weight outside
    import random
    rng, worst = random.Random(0), 0.
    for _ in range(200):
        w, eps, cap = np.exp(rng.uniform(-3, 4)), rng.choice([0, .05, .1, .2]), rng.choice([0, .38])
        for mode in ('target', 'hard'):
            A1, B1, A0, B0 = (float(np.ravel(c)[0]) for c in tct.coefficients(np.array([w]), eps, mode, cap if mode == 'target' else 0.))
            for y, A, B in ((1., A1, B1), (0., A0, B0)):
                tn = float(np.ravel(tct.caps_neg_target(np.array([w]), eps / 2, cap))[0]) if cap and mode == 'target' else eps / 2
                t = 1 - eps / 2 if y else tn
                if mode == 'target':
                    f = lambda l, yy: F.binary_cross_entropy_with_logits(l, torch.full_like(l, t), pos_weight=torch.tensor(w, dtype=l.dtype), reduction='none')
                else:
                    f = lambda l, yy: F.binary_cross_entropy_with_logits(l, torch.full_like(l, t), reduction='none') * (w if y else 1.)
                worst = max(worst, np.abs(grad(f, y) - ((A + B) * p - A)).max() / max(1, w))
    rows.append(dict(loss='weighted BCE (200 random w, eps, cap)', max_grad_error=worst))
    t = pd.DataFrame(rows); t.to_csv(OUT / 'theory_check.csv', index=False); print(t.to_string())
    c0 = json.load(open(R / 'runs/lodo/G1_C0_s605/PETA/metrics.json'))
    print('C0 label_smoothing', c0['label_smoothing'], 'tau_eff', set(c0['tct']['tau_eff']))
    c = tct.coefficients(np.array([19.]), .1, 'target'); print('w=19, eps=.1: tau_eff', tct.tau_eff(*c), 'p* at eta=0:', tct.p_star(np.array([0.]), *c), '-> tie at 0.5 is decided negative (p > 0.5)')
    man = pd.read_csv(R / 'analysis/posthoc_manifest.csv', dtype={'seed': str}); man = man[man.protocol == 'G1']
    ties = tot = 0
    for r in man.itertuples():
        zz_ = np.load(rundir('G1', r.config, r.seed, r.fold) / 'probe.npz')['logits']; ties += int((zz_ == 0).sum()); tot += zz_.size
    print('logits exactly 0 on held-out:', ties, 'of', tot)


def boot_stats(W, z, y, t):
    """H, mA, F1 for each row of image weights W (B, N). Validity is re-evaluated per resample."""
    v = y.any(0); p, y = (z > t)[:, v], y[:, v]
    f = lambda a: W @ a.astype(np.float32)
    gp = f(y); gn = f(~y); tp = f(p & y); tn = f(~p & ~y); ok = gp > 0
    ma = (np.where(ok, (tp / np.maximum(gp, 1) + tn / np.maximum(gn, 1)) / 2, 0).sum(1)) / ok.sum(1)
    i = (p & y).sum(1); n = W.sum(1)
    pr, rc = (W @ (i / np.maximum(p.sum(1), 1)).astype(np.float32)) / n, (W @ (i / np.maximum(y.sum(1), 1)).astype(np.float32)) / n
    f1 = 2 * pr * rc / (pr + rc)
    return np.stack([2 * ma * f1 / (ma + f1), ma, f1])


B_ = 1000


def mimic_fold(f):
    import ext_losses as ex
    rng = np.random.default_rng(20261220 + FOLDS.index(f))
    rows, bs, W = [], {}, None
    for s in ('605', '606', '607'):
        h = np.load(rundir('G1', 'C0', s, f) / 'probe.npz'); z0, y = h['logits'], h['labels'] > 0
        pi = np.array(json.load(open(rundir('G1', 'C0', s, f) / 'metrics.json'))['tct']['prior'])
        if W is None:
            N = len(y); W = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(B_)]).astype(np.float32)
        v = y.any(0)
        for k in ('ASL', 'SPA', 'FOCAL'):
            g = np.load(rundir('G1', f'EXT_C{k}', s, f) / 'probe.npz'); assert np.array_equal(g['labels'] > 0, y)
            tau = float(np.interp(0, ex.Z, ex.ETA[k])); t0 = np.log(tau / (1 - tau)) if k != 'FOCAL' else 0.
            a, b = score(g['logits'], y, 0.), score(z0, y, t0); b5 = score(z0, y, 0.)
            P, Q = g['logits'] > 0, z0 > t0
            r = dict(loss=k, seed=s, fold=f, tau=tau)
            for n, i in zip(('H', 'mA', 'F1'), range(3)):
                r[n + '_loss'], r[n + '_bce'], r['d' + n], r['d' + n + '_vs_bce05'] = 100 * a[i], 100 * b[i], 100 * (b[i] - a[i]), 100 * (a[i] - b5[i])
            for n, mk in (('all40', np.ones(40, bool)), ('valid', v), ('rare', v & (pi < .05)), ('common', v & (pi >= .05))):
                I, U = (P & Q)[:, mk].sum(), (P | Q)[:, mk].sum()
                r['agree_' + n], r['jacc_' + n], r['n_' + n] = 100 * (P == Q)[:, mk].mean(), 100 * I / U if U else np.nan, int(mk.sum())
                lab = [(P[:, j] & Q[:, j]).sum() / u for j in np.flatnonzero(mk) if (u := (P[:, j] | Q[:, j]).sum())]
                r['jacc_macro_' + n], r['empty_union_' + n] = 100 * np.mean(lab), int(mk.sum()) - len(lab)
            rows.append(r)
            bs.setdefault(k, []).append(100 * (boot_stats(W, z0, y, t0) - boot_stats(W, g['logits'], y, 0.)))
    return rows, {k: np.mean(x, 0) for k, x in bs.items()}


def mimic(procs):
    with Pool(3) as pool:
        res = pool.map(mimic_fold, FOLDS)
    d = pd.DataFrame(sum((r for r, _ in res), [])); d.to_csv(OUT / 'mimic_per_run.csv', index=False)
    num = [c for c in d if c not in ('loss', 'seed', 'fold')]
    g = d.groupby('loss')[num].mean()
    pd.set_option('display.width', 250)
    print(g[[c for c in num if c[:2] not in ('n_',)]].T.round(3).to_string())
    print(d.groupby(['loss', 'fold'])[['dH', 'dmA', 'dF1', 'agree_valid', 'jacc_valid', 'jacc_rare']].mean().round(2).to_string())
    print('sd of seed means', d.groupby(['loss', 'seed'])[['dH', 'dmA', 'dF1', 'jacc_valid']].mean().groupby('loss').std().round(3).to_string())
    rows = []
    for k in ('ASL', 'SPA', 'FOCAL'):
        x = np.mean([b[k] for _, b in res], 0)
        for i, n in enumerate(('H', 'mA', 'F1')):
            lo, hi = np.percentile(x[i], [2.5, 97.5]); rows.append(dict(loss=k, metric=n, bce_minus_loss=g.loc[k, 'd' + n], lo=lo, hi=hi, resamples=B_))
    b = pd.DataFrame(rows); b.to_csv(OUT / 'mimic_bootstrap.csv', index=False); print(b.round(3).to_string())


def flood():
    rows = []
    man = pd.read_csv(R / 'analysis/posthoc_manifest.csv', dtype={'seed': str})
    man = man[man.protocol.eq('G1') & ~man.config.str.match(r'(BB|CRT|GRADX?|EXT)_')]
    base = {}
    for r in man[man.config.isin(['C0', 'E9L_C0'])].itertuples():
        base[r.config[:-2], r.seed, r.fold] = (np.load(rundir('G1', r.config, r.seed, r.fold) / 'probe.npz')['logits'] > 0).mean(0)
    for r in man.itertuples():
        pre = 'E9L_' if r.config.startswith('E9L_') else ''
        if (pre, r.seed, r.fold) not in base:
            continue
        d = rundir('G1', r.config, r.seed, r.fold); h = np.load(d / 'probe.npz')
        tau = json.load(open(d / 'metrics.json'))['tct']['tau_eff']
        if any(t is None for t in tau):
            continue
        rate, b = (h['logits'] > 0).mean(0), base[pre, r.seed, r.fold]
        for j in range(40):
            rows.append(dict(set='E9' if pre else 'PAR', config=r.config, seed=r.seed, fold=r.fold, attr=j, tau=tau[j], warned=tau[j] <= 1e-9, rate=rate[j],
                             base_common=b[j] > .9, flood=rate[j] > .9 and b[j] <= .9, scored=h['labels'][:, j].any()))
    c = pd.read_csv(R / 'runs/coco_e8/flood.csv'); cb = c[c.config == 'C0'].set_index(['seed', 'attr']).pos_rate_test
    c['base_common'] = [cb[s, a] > .9 for s, a in zip(c.seed, c.attr)]
    yt = np.load(R / 'runs/coco_e8/labels.npz'); sc = dict(zip(yt['names'], yt['y_test'].any(0)))
    for r in c.itertuples():
        rows.append(dict(set='COCO', config=r.config, seed=str(r.seed), fold='val2017', attr=r.attr, tau=r.tau, warned=r.tau <= 0, rate=r.pos_rate_test,
                         base_common=r.base_common, flood=r.pos_rate_test > .9 and not r.base_common, scored=sc[r.attr]))
    d = pd.DataFrame(rows); d.to_csv(OUT / 'flood_cells.csv', index=False)
    out = []
    for (s, sub), x in it.chain(((('PAR', 'all'), d[d.set == 'PAR']),), ((('E9 s605', 'all'), d[(d.set == 'E9') & (d.seed == '605')]),), ((('COCO', 'all'), d[d.set == 'COCO']),)):
        for lab, q in (('all columns', x), ('scored', x[x.scored])):
            w = q[q.warned]
            out.append(dict(set=s, labels=lab, configs=q.config.nunique(), cells=len(q), warned=len(w), hit=int(w.flood.sum()), false_alarm=int((~w.flood).sum()), missed=int((q.flood & ~q.warned).sum()),
                            warned_but_C0_common=int(w.base_common.sum()), tau_exactly_0=int((w.tau.abs() < 1e-9).sum()), min_rate_warned=w.rate.min(), distinct_warned=len(w.drop_duplicates(['config', 'fold', 'attr']))))
    t = pd.DataFrame(out); t['precision'] = t.hit / t.warned; t.to_csv(OUT / 'flood_summary.csv', index=False); print(t.round(3).to_string())
    print(d[d.warned].groupby(['set', 'config', 'seed']).flood.agg(['sum', 'size']).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['runs', 'tables', 'theory', 'mimic', 'flood'])
    ap.add_argument('--procs', type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    {'runs': lambda: runs(a.procs), 'tables': tables, 'theory': theory, 'mimic': lambda: mimic(a.procs), 'flood': flood}[a.cmd]()
