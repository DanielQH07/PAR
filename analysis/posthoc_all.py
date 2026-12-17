"""CPU: manifest + post-hoc threshold audit of every LODO run (plan 2026-12-16, steps 1-3).

  python analysis/posthoc_all.py manifest            -> analysis/posthoc_manifest.csv
  python analysis/posthoc_all.py audit --procs 5     -> analysis/posthoc_all.csv (resumable)
  python analysis/posthoc_all.py weights             -> analysis/weights_audit.csv (C7 vs C12all, C12)
  python analysis/posthoc_all.py summary             -> analysis/posthoc_summary.md

Strategies, grid and budget are those of threshold_audit.py (same functions). Thresholds are chosen on source-val
and frozen before the held-out domain is scored; attr_oracle uses held-out labels and is diagnostic only.
Protocols: G1 = challenge LODO (ann/), L1 = official UPAR LOO without RAP2 (ann_loo/). They are never pooled.
"""
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]
import tct  # noqa: E402
import threshold_audit as ta  # noqa: E402

FOLDS = ta.FOLDS
CSVS = {'G1': ('ann/train/gt.csv', 'ann/val/gt.csv'), 'L1': ('ann_loo/train/gt.csv', 'ann_loo/{held}/val/gt.csv')}
MAN, OUT = Path('analysis/posthoc_manifest.csv'), Path('analysis/posthoc_all.csv')
WEI, SUM = Path('analysis/weights_audit.csv'), Path('analysis/posthoc_summary.md')
STRATS = ['fixed', 'glob_val', 'kappa_val', 'attr_val', 'attr_oracle']


def read(path):
    rows = list(csv.reader(open(path)))
    return rows[0][1:], np.array([r[0].split('/')[0] for r in rows[1:]]), np.array([[float(v) for v in r[1:]] for r in rows[1:]])


def prior_counts(protocol, held):
    """Annotated-scope (positives, total) on the training domains of this protocol's own split."""
    names, dom, lab = read(CSVS[protocol][0])
    pos, tot = np.zeros(len(names)), np.zeros(len(names))
    for d in set(dom[dom != held]):
        s = lab[dom == d].sum(0)
        pos += s
        tot += np.where(s >= 1, (dom == d).sum(), 0)
    return names, pos, tot


def manifest():
    ref = {}
    for p in CSVS:
        for held in FOLDS:
            names, dom, lab = read(CSVS[p][1].format(held=held))
            ref[p, held] = (names, lab[dom == held], dom[dom != held], lab[dom != held])
    rows = []
    for d in sorted(Path('runs/lodo').glob('*_C*_s60?/*')):
        (p, c, s), held = d.parent.name.split('_'), d.name
        if p not in CSVS:  # BB_/CRT_/GRAD_ runs use the G1 split; keep the prefix in the config name
            p, c = 'G1', f'{p}_{c}'
        row = dict(protocol=p, config=c, seed=s.lstrip('s'), fold=held, status='ok', note='')
        try:
            m = json.load(open(d / 'metrics.json'))
            h, v = np.load(d / 'probe.npz'), np.load(d / 'probe_val.npz')
            names, yh, dv, yv = ref[p, held]
            bad = []
            if m['tct']['attribute_names'] != names: bad.append('attribute order')
            if not np.array_equal(h['labels'], yh): bad.append('held-out labels/order != csv')
            if not (np.array_equal(v['domains'], dv) and np.array_equal(v['labels'], yv)): bad.append('source-val != csv')
            if not (np.isfinite(h['logits']).all() and np.isfinite(v['logits']).all()): bad.append('non-finite logits')
            H = ta.heldout(h['logits'], h['labels'], held, 0.0)[0]
            row.update(H_raw=H, H_metrics=m['prepare']['raw']['Challenge_Avg'], n_held=len(yh), n_val=len(yv),
                       n_valid_attr=int((yh.sum(0) > 0).sum()))
            if abs(H - row['H_metrics']) > 1e-6: bad.append('raw H != metrics.json')
            if bad: row.update(status='bad', note='; '.join(bad))
        except (OSError, KeyError, ValueError) as e:
            row.update(status='bad', note=repr(e))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(MAN, index=False)
    print(df.groupby(['protocol', 'status']).size())
    print(df[df.status != 'ok'].to_string())


def audit_one(job):
    p, c, s, held, pi = job
    d = Path(f'runs/lodo/{c}_s{s}/{held}' if '_' in c else f'runs/lodo/{p}_{c}_s{s}/{held}')
    v, h = np.load(d / 'probe_val.npz'), np.load(d / 'probe.npz')
    vs, zh, yh = ta.make(v['logits'], v['labels'], v['domains']), h['logits'], h['labels']
    n = zh.shape[1]
    ref = ta.challenge_score(v['labels'], 1 / (1 + np.exp(-v['logits'])), v['domains'])['Challenge_Avg']
    assert abs(ta.mean_h(vs, np.zeros(n)) - ref) < 1e-9, (job[:4], 'fast scorer mismatch')
    g = max(ta.GRID, key=lambda o: ta.mean_h(vs, np.full(n, o)))
    ks = np.round(np.arange(0, 1.001, 0.05), 2)
    kthr = {k: np.log(t / (1 - t)) for k in ks for t in [pi ** k * 0.5 ** (1 - k)]}
    kb = max(ks, key=lambda k: ta.mean_h(vs, kthr[k]))
    res = {'fixed': np.zeros(n), 'glob_val': np.full(n, g), 'kappa_val': kthr[kb],
           'attr_val': ta.coordinate_ascent(vs, n),
           'attr_oracle': ta.coordinate_ascent(ta.make(zh, yh, np.full(len(yh), held)), n)}
    out = []
    for strat, thr in res.items():
        H, mA, F1 = ta.heldout(zh, yh, held, thr)
        out.append(dict(protocol=p, config=c, seed=s, fold=held, strategy=strat,
                        val_H=np.nan if strat == 'attr_oracle' else ta.mean_h(vs, thr), H=H, mA=mA, F1=F1,
                        kappa=kb if strat == 'kappa_val' else '', offset=g if strat == 'glob_val' else ''))
    return out


def audit(procs):
    man = pd.read_csv(MAN, dtype={'seed': str})
    man = man[man.status == 'ok']
    done = set()
    if OUT.exists():
        o = pd.read_csv(OUT, dtype={'seed': str})
        done = set(zip(o.protocol, o.config, o.seed, o.fold))
    pri = {}
    for p in CSVS:
        for f in FOLDS:
            _, pos, tot = prior_counts(p, f)
            pri[p, f] = np.clip(pos / np.maximum(tot, 1), 1e-4, 1 - 1e-4)
    jobs = [(r.protocol, r.config, r.seed, r.fold, pri[r.protocol, r.fold]) for r in man.itertuples()
            if (r.protocol, r.config, r.seed, r.fold) not in done]
    print(len(jobs), 'runs to audit', flush=True)
    with Pool(procs) as pool:
        for i, rows in enumerate(pool.imap_unordered(audit_one, jobs), 1):
            pd.DataFrame(rows).to_csv(OUT, mode='a', header=not OUT.exists(), index=False)
            r = rows[0]
            print(i, r['protocol'], r['config'], r['seed'], r['fold'],
                  ' '.join(f"{x['strategy']}={100 * x['H']:.2f}" for x in rows), flush=True)


def weights():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows = []
    for held in FOLDS:
        names, pos, tot = prior_counts('G1', held)
        for s in ('605', '606', '607'):
            z, info = {}, {}
            for c in ('C7', 'C12', 'C12all'):
                d = Path(f'runs/lodo/G1_{c}_s{s}/{held}')
                h = np.load(d / 'probe.npz')
                z[c], y = h['logits'], h['labels']
                info[c] = json.load(open(d / 'metrics.json'))['tct']
            w7, w12 = (np.array(info[c]['pos_weight']) for c in ('C7', 'C12all'))
            t7 = tct.caps_neg_target(w7, 0.05, 0.38)
            tau7 = tct.tau_eff_for(w7, 0.1, 'target', 0.38)
            assert np.allclose(tau7, info['C7']['tau_eff']) and np.allclose(tau7, info['C12all']['tau_eff'])
            for j, n in enumerate(names):
                ok = 0 < y[:, j].sum() < len(y)
                ap = {c: average_precision_score(y[:, j], z[c][:, j]) * 100 if ok else np.nan for c in z}
                au = {c: roc_auc_score(y[:, j], z[c][:, j]) * 100 if ok else np.nan for c in z}
                rows.append(dict(seed=s, fold=held, attribute=n, train_pos=int(pos[j]), prior=pos[j] / max(tot[j], 1),
                                 w_C7=w7[j], w_C12=w12[j], w_ratio=w12[j] / w7[j], tau=tau7[j], t_neg_C7=t7[j], t_neg_C12=0.05,
                                 pstar_neg_C7=w7[j] * t7[j] / (w7[j] * t7[j] + 1 - t7[j]), pstar_neg_C12=0.05,
                                 capped=bool(t7[j] < 0.05 - 1e-12), AP_C7=ap['C7'], AP_C12=ap['C12'], AP_C12all=ap['C12all'],
                                 dAP_C12all=ap['C7'] - ap['C12all'], dAUC_C12all=au['C7'] - au['C12all'],
                                 dAP_C12=ap['C7'] - ap['C12'], dAUC_C12=au['C7'] - au['C12']))
    pd.DataFrame(rows).to_csv(WEI, index=False)
    print('wrote', WEI, len(rows))


def md(df):
    cols = [df.index.name or ''] + [str(c) for c in df.columns]
    body = ['| ' + ' | '.join([str(i)] + [f'{v:.2f}' if isinstance(v, float) else str(v) for v in r]) + ' |'
            for i, r in zip(df.index, df.itertuples(index=False))]
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] + body)


def paired(df, a, b, strat_a, strat_b=None, metric='H'):
    k = ['seed', 'fold']
    x = df[(df.config == a) & (df.strategy == strat_a)].set_index(k)[metric]
    y = df[(df.config == b) & (df.strategy == (strat_b or strat_a))].set_index(k)[metric]
    return ((x - y).dropna() * 100)


def summary():
    o = pd.read_csv(OUT, dtype={'seed': str})
    t = ['# Post-hoc audit (tự sinh bởi analysis/posthoc_all.py summary)\n',
         'H thang 0–100, trung bình đều ba fold rồi qua seed. Ngưỡng chọn trên source-val; `attr_oracle` dùng nhãn held-out, chỉ để chẩn đoán.\n']
    for p, g in o.groupby('protocol'):
        full = g.groupby(['config', 'seed', 'strategy']).filter(lambda x: len(x) == 3)
        ps = full.groupby(['config', 'seed', 'strategy']).H.mean().mul(100)
        tab = ps.groupby(['config', 'strategy']).mean().unstack()[STRATS]
        tab.insert(0, 'seeds', ps.groupby('config').apply(lambda x: x.index.get_level_values('seed').nunique()))
        t += [f'\n## {p}: H theo cấu hình × cách chọn ngưỡng\n', md(tab.sort_values('attr_val', ascending=False))]
        pairs = [('C7', 'C12all'), ('C7', 'C12'), ('C7', 'C8c'), ('C7', 'C11a'), ('C7', 'C5'), ('C4', 'C5'), ('C4', 'C0'), ('C7', 'C0'),
                 ('C7', 'C16'), ('C16', 'C12all'), ('C7', 'C17'), ('C17', 'C12all'), ('CRT_C4', 'CRT_C5'), ('BB_C4', 'BB_C5'), ('CRT_C5', 'C5'), ('CRT_C4', 'C4')]
        rows = []
        for a, b in pairs:
            for s in STRATS:
                for m in ('H', 'mA', 'F1') if s in ('fixed', 'attr_val') else ('H',):
                    d = paired(g, a, b, s, metric=m)
                    if d.empty:
                        continue
                    sd, pa = d.groupby('seed').mean(), d.xs('PA100k', level='fold')
                    rows.append({'cặp': f'{a}−{b}', 'ngưỡng': s, 'metric': m, 'n': len(d), 'Δ': d.mean(), 'thắng': f'{(d > 0).sum()}/{len(d)}',
                                 'Δ từng seed': ' / '.join(f'{v:+.2f}' for v in sd), 'Δ Market': d.xs('Market1501', level='fold').mean(),
                                 'Δ PA100k': pa.mean(), 'Δ PETA': d.xs('PETA', level='fold').mean()})
        t += [f'\n## {p}: so sánh ghép cặp (điểm)\n', md(pd.DataFrame(rows).set_index('cặp'))]
    if WEI.exists():
        w = pd.read_csv(WEI).dropna(subset=['dAP_C12all'])
        w['nhóm'] = np.select([w.capped & (w.prior < .05), ~w.capped & (w.prior < .05), w.capped], ['hiếm, bị cap', 'hiếm, không cap', 'cap, không hiếm'], 'còn lại')
        gr = w.groupby(['fold', 'nhóm']).agg(n=('dAP_C12all', 'size'), dAP=('dAP_C12all', 'mean'), dAUC=('dAUC_C12all', 'mean'), tong_dAP=('dAP_C12all', 'sum'), w_ratio=('w_ratio', 'mean'))
        gr['% tổng ΔAP của fold'] = 100 * gr.tong_dAP / gr.groupby('fold').tong_dAP.transform('sum')
        gr.index = [' · '.join(i) for i in gr.index]
        t += ['\n## C7 − C12all theo nhóm thuộc tính (G1, 3 seed; n = thuộc tính × seed)\n', md(gr)]
        r = []
        for f, x in w.groupby('fold'):
            m = x.groupby('attribute').agg(d=('dAP_C12all', 'mean'), r=('w_ratio', 'mean'), p=('prior', 'mean'))
            r.append({'fold': f, 'n thuộc tính': len(m), 'Spearman(ΔAP, log w_C12/w_C7)': m.d.corr(np.log(m.r), method='spearman'),
                      'Spearman(ΔAP, log prior)': m.d.corr(np.log(m.p), method='spearman')})
        t += ['\n## ΔAP theo log tỷ lệ w trong từng fold\n', md(pd.DataFrame(r).set_index('fold'))]
    SUM.write_text('\n'.join(t) + '\n')
    print('\n'.join(t))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['manifest', 'audit', 'weights', 'summary'])
    ap.add_argument('--procs', type=int, default=5)
    a = ap.parse_args()
    {'manifest': manifest, 'audit': lambda: audit(a.procs), 'weights': weights, 'summary': summary}[a.cmd]()
