"""Run matched source checkpoint selection. One GPU process per experiment."""
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from tct3.budget import Budget, cols

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent/'PAR'
OUT = ROOT.parent/'baseline_runs/review'
FOLDS = ['PA100k','Market1501','PETA']
RULES = ['C7','C12all','two_way','db_focal']


def objective(rule,fold):
    if rule == 'C7':
        return ['--label-smoothing','0.1','--pos-power','0.5','--neg-pstar-cap','0.38']
    if rule == 'C12all':
        return ['--label-smoothing','0.1','--tct-tau-json',ROOT/f'research/tau/C7_{fold}.json','--tct-scope','all']
    return ['--label-smoothing','0','--pos-power','0','--loss-control',rule]


def command(path,seed,fold,rule,workers):
    return [sys.executable,'-u',ROOT/'src/train.py','--train-csv',DATA/'ann/train/gt.csv',
            '--val-csv',DATA/'ann/val/gt.csv','--image-root',DATA/'images','--output-dir',path,
            '--held-out-domain',fold,'--arch','b16','--weights',DATA/'weights_own/metaclip_b16',
            '--size','256','128','--llrd','0.8','--workers',str(workers),'--cuda-allocator-gb','16',
            '--unfreeze','12','--ft-samples','180000','--epochs','3','--lp-epochs','1',
            '--seed',str(seed),'--audit-selection',*objective(rule,fold)]


def run(path,seed,fold,rule):
    for workers in (2,0):
        if (OUT/'STOP').exists():
            sys.exit('STOP requested')
        if path.exists():
            path.rename(OUT/f'incomplete-{path.name}-{time.time_ns()}')
        if shutil.disk_usage(OUT).free < 4_000_000_000:
            sys.exit('Insufficient free space')
        print(time.ctime(),path.name,workers,flush=True)
        with (OUT/f'{path.name}.log').open('a') as log:
            result=subprocess.run(command(path,seed,fold,rule,workers),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode==0:
            return
    sys.exit(f'Failed twice: {path.name}')


def score(budget,path,seed,fold,rule):
    m=json.loads((path/'metrics.json').read_text())
    ft=[r for r in m['history'] if r['phase']=='ft']
    assert m['held_out_domain']==fold and m['seed']==seed
    assert m['selected_epochs']==dict(H=max(ft,key=lambda r:r['Challenge_Avg'])['epoch'],
        map=max(ft,key=lambda r:r['source_map'])['epoch'], final=ft[-1]['epoch'])
    blocks=[]
    for key,epoch in m['selected_epochs'].items():
        scores=budget.scores(path if key=='H' else path/key,fold,False)
        blocks.append(scores.assign(seed=seed,fold=fold,method=rule,selector=key,epoch=epoch))
    for a in blocks:
        for b in blocks:
            if a.epoch.iloc[0]==b.epoch.iloc[0]:
                np.testing.assert_allclose(a[cols],b[cols],atol=1e-6)
    return pd.concat(blocks)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    lock=(OUT/'lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    budget=Budget(DATA)
    rows=[]
    for seed in range(605,608):
        for fold in FOLDS:
            for rule in RULES:
                path=OUT/f'{rule}_s{seed}_{fold}'
                if not (path/'metrics.json').exists():
                    run(path,seed,fold,rule)
                rows.append(score(budget,path,seed,fold,rule))
                pd.concat(rows).to_csv(OUT/'selection.tmp',index=False)
                (OUT/'selection.tmp').replace(OUT/'selection.csv')
                # Only discard newly generated scratch weights after all three probes validate.
                (path/'best_ema.pth').unlink(missing_ok=True)
                print(time.ctime(),'validated',len(rows),flush=True)
    df=pd.concat(rows)
    assert df.groupby(['method','selector','seed']).size().eq(51).all()
    df.groupby(['method','selector'])[cols].mean().to_csv(OUT/'selection_summary.csv')


if __name__=='__main__':
    main()
