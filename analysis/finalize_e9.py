"""CPU-only, run from PAR. Preserve the 432-run snapshot and validate the nine additions."""
from pathlib import Path
from itertools import product
from tempfile import TemporaryDirectory
import json
import shutil
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
import posthoc_all as post
import matched_threshold as match
from audit_ijcai import score, rundir

OUT = Path('analysis/audit_441')
KEY = ['protocol', 'config', 'seed', 'fold']
SIX = ['E9L_' + x for x in ['C0', 'C1', 'C4', 'C5', 'C7', 'C16']]
SEEDS = [605, 606]


def snapshot(folder):
    post.MAN = folder / 'posthoc_manifest.csv'
    post.OUT = folder / 'posthoc_all.csv'
    post.manifest()
    man = pd.read_csv(post.MAN)
    old = pd.read_csv('analysis/posthoc_manifest.csv')
    assert len(man) == 441 and man.status.eq('ok').all()
    before = old.set_index(KEY, verify_integrity=True)
    after = man.set_index(KEY, verify_integrity=True)
    expected = set(product(['G1'], SIX[:3], [606], post.FOLDS))
    assert set(after.index) - set(before.index) == expected and len(before) == 432
    pd.testing.assert_frame_equal(before, after.loc[before.index])
    shutil.copyfile('analysis/posthoc_all.csv', post.OUT)
    post.audit(4)
    scores = pd.read_csv(post.OUT)
    assert len(scores) == 441 * 5 and not scores.duplicated(KEY + ['strategy']).any()
    assert set(scores.strategy) == set(post.STRATS)
    assert np.isfinite(scores[['H','mA','F1']]).all().all()
    target = folder / 'matched_threshold.csv'
    match.main(post.MAN, target)
    matched = pd.read_csv(target)
    idx = ['config','seed','fold','strategy']
    orig = pd.read_csv('analysis/matched_threshold.csv').set_index(idx, verify_integrity=True)
    pd.testing.assert_frame_equal(orig, matched.set_index(idx, verify_integrity=True).loc[orig.index])
    return scores, matched


def e9_data(scores, matched, folder):
    idx = KEY[1:]
    e = scores[scores.config.str.startswith('E9L_')].pivot(index=idx, columns='strategy', values='H')
    q = matched[matched.config.str.startswith('E9L_')].pivot(index=idx, columns='strategy', values='H')
    data = e.join(q).mul(100).reset_index()
    assert len(data) == 42 and not data.isna().any().any()
    cells = []
    for r in data.itertuples():
        path = rundir('G1', r.config, r.seed, r.fold)
        m = json.loads((path/'metrics.json').read_text())
        assert m['seed'] == r.seed and m['held_out_domain'] == r.fold
        probe = np.load(path/'probe.npz')
        y, z = probe['labels'], probe['logits']
        base = np.load(rundir('G1','E9L_C0',r.seed,r.fold)/'probe.npz')
        assert np.array_equal(y, base['labels'])
        assert abs(score(z,y,0)[0]*100 - r.fixed) < 1e-6
        rate = (z>0).mean(0)
        common = (base['logits']>0).mean(0) > .9
        for j, tau in enumerate(m['tct']['tau_eff']):
            cells.append(dict(config=r.config, seed=r.seed, fold=r.fold, attr=j, tau=tau,
                              warned=tau<=0, rate=rate[j], scored=bool(y[:,j].any()),
                              flood=bool(rate[j]>.9 and not common[j])))
    data.to_csv(folder/'e9_folds.csv',index=False)
    cells = pd.DataFrame(cells)
    cells.to_csv(folder/'e9_flood_cells.csv',index=False)
    return data, cells


def summarize(data,cells,folder):
    cols = ['fixed','matched_caps','attr_val','attr_oracle']
    seed = data.groupby(['seed','config'])[cols].mean()
    assert set(seed.index)==set(product(SEEDS,SIX+['E9L_C12all']))
    groups = [(str(s),seed.loc[s],cells[cells.seed==s]) for s in SEEDS]
    groups.append(('mean',seed.groupby('config').mean(),cells))
    means, summaries, warnings = [], [], []
    for label,g,x in groups:
        means.append(g.assign(seeds=label))
        for names in [SIX,[c for c in SIX if c!='E9L_C4']]:
            a = g.loc[names]
            i,j = np.triu_indices(len(a),1)
            gaps = np.abs(a.values[i]-a.values[j])
            summaries.append(dict(seeds=label,configs=len(a),**a.apply(np.ptp).to_dict(),
                pairs=len(i),matched_closer=int((gaps[:,1]<gaps[:,0]).sum()),
                tuned_closer=int((gaps[:,2]<gaps[:,0]).sum()),kendall=kendalltau(a.fixed,a.attr_val).statistic))
        for panel in [x[x.config.isin(SIX)],x]:
            for mode,y in [('all',panel),('scored',panel[panel.scored])]:
                w = y[y.warned]
                warnings.append(dict(seeds=label,configs=y.config.nunique(),columns=mode,cells=len(y),
                    warned=len(w),hits=w.flood.sum(),false_alarm=(~w.flood).sum(),
                    missed=(y.flood & ~y.warned).sum(),distinct=w.drop_duplicates(['config','fold','attr']).shape[0]))
    for name,frame in [('e9_means',pd.concat(means).reset_index()),('e9_ranges',pd.DataFrame(summaries)),
                       ('e9_flood',pd.DataFrame(warnings))]:
        frame.to_csv(folder/(name+'.csv'),index=False)
        print(frame.round(4).to_string(index=False))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        folder = Path(temp)
        scores,matched = snapshot(folder)
        data,cells = e9_data(scores,matched,folder)
        summarize(data,cells,folder)
        for f in folder.glob('*.csv'):
            f.replace(OUT/f.name)
