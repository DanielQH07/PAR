"""Sequential placement experiments. Resume by relaunching the same command."""
from pathlib import Path
from review_queue import ROOT, OUT as SHARED, DATA, FOLDS, score, command, Budget
import review_queue
import argparse, os, sys, fcntl, json, shutil, subprocess,time
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score
DATA=DATA.resolve() if not os.getenv('PLACEMENT_DATA') else Path(os.environ['PLACEMENT_DATA']).resolve()
OUT=SHARED.parent/'placement' if not os.getenv('PLACEMENT_OUT') else Path(os.environ['PLACEMENT_OUT']).resolve()
CROSSED = ('C18', 'C19', 'TargetNeg', 'TargetPos')


def reviewer_plan():
    for arch, seeds in [('b16', (605, 606, 607)), ('dinov3l', (605, 606))]:
        for seed in seeds:
            for fold in FOLDS:
                yield arch, seed, fold, 'SmoothBCE'
    for seed in (605, 606, 607):
        for fold in FOLDS:
            for rule in ('TargetNeg', 'TargetPos'):
                yield 'b16', seed, fold, rule


def plan():
    for arch,n in [('b16',3),('dinov3l',2)]:
        for s in range(605,605+n):
            for r in ('C4','C5'):
                yield arch,s,'PA100k',r
    for arch,n,rules in [('b16',3,['C18','C19']),('dinov3l',2,['C2']),('b16',3,['LogQ1'])]:
        for s in range(605,605+n):
            for f in FOLDS:
                for r in rules:
                    yield arch,s,f,r
    for s in (605,606):
        for r in ('C1','C4','C5'):
            yield 'coco',s,'val2017',r
    for s in (605,606,607):
        for f in FOLDS:
            for r in ('LogQ025','ExampleQ025'):
                yield 'b16',s,f,r

def exponent(r):
    return {'SmoothBCE':0.,'C2':.5,'LogQ1':1.,'LogQ025':.25,'ExampleQ025':.25}.get(r,.75)

def args_for(path,arch,s,f,r,workers):
    review_queue.DATA=DATA
    args=command(path,s,f,'C7',workers)
    args=args[:args.index('--label-smoothing')]
    args+=['--label-smoothing','0.1','--pos-power',str(exponent(r)),
           '--weight-mode','hard' if r in ('C2','C5','ExampleQ025') else 'target','--pw-scope','all']
    if r in CROSSED:
        args+=['--placement-cell',r]
    if arch=='dinov3l':
        for flag,value in [('--arch',arch),('--unfreeze','24'),('--llrd','0.85'),
                           ('--weights',DATA/'weights_own/dinov3_l16'),('--cuda-allocator-gb','18.3')]:
            args[args.index(flag)+1]=value
        gpu_query = ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits']
        device = os.getenv('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
        if device:
            gpu_query.extend(['--id', device])
        free = int(subprocess.check_output(gpu_query).splitlines()[0])
        if workers==0 or free<20000: args.append('--grad-ckpt')
    return list(map(str,args))

def validate(path,job,budget,support):
    arch,s,f,r=job
    meta=json.loads((path/'metrics.json').read_text())
    assert meta['arch']==arch and meta['placement_cell']==(r if r in CROSSED else None)
    assert meta['weight_mode']==('hard' if r in ('C2','C5','ExampleQ025') else 'target')
    assert meta['pos_power']==exponent(r)
    assert np.isfinite([h['train_loss'] for h in meta['history']]).all()
    if r in ('SmoothBCE', 'TargetNeg', 'TargetPos'):
        assert meta['label_smoothing'] == .1
        assert not any(meta.get(k) for k in ('logit_adjust', 'neg_pstar_cap', 'focal', 'attr_pw'))
        weights = np.asarray(meta['tct']['pos_weight'])
        if r == 'SmoothBCE':
            np.testing.assert_array_equal(weights, 1.)
        else:
            target_pos = .95*weights/(.95*weights+.05) if r == 'TargetPos' else .95
            target_neg = .05*weights/(.05*weights+.95) if r == 'TargetNeg' else .05
            for key, expected in [('mass_pos', weights), ('mass_neg', 1.),
                                  ('effective_pos', target_pos), ('effective_neg', target_neg)]:
                np.testing.assert_allclose(meta['tct'][key], expected, rtol=1e-6)
    df=score(budget,path,s,f,r).reset_index(drop=True).assign(arch=arch)
    df['AP']=np.nan
    keep=budget.keep[budget.dom==f]
    for key in ('H','map','final'):
        with np.load((path if key=='H' else path/key)/'probe.npz') as z:
            y,x=z['labels'][keep],z['logits'][keep]
        for i in df.index[df.selector==key]:
            j=budget.v.columns.get_loc(df.at[i,'label'])
            df.at[i,'AP']=100*average_precision_score(y[:,j],x[:,j])
    assert np.isfinite(df.AP).all()
    df=df.merge(support,on=['label','fold'],how='left',validate='many_to_one')
    assert df.strict.notna().all() and df.strict.sum()==3*{'PA100k':13,'Market1501':11,'PETA':14}[f]
    return df

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scope', choices=['all','checkpoint','remaining','factorial','dino','logq1','coco','q025','reviewer33'], default='all')
    parser.add_argument('--list', action='store_true')
    options=parser.parse_args()
    reviewer = options.scope == 'reviewer33'
    jobs = list(reviewer_plan() if reviewer else plan())
    assert len(set(jobs)) == len(jobs) == (33 if reviewer else 67)
    if not reviewer:
        assert [list(j) for j in jobs]==json.loads((ROOT/'placement_inputs/full_plan.json').read_text())
    scopes={'all':(0,67),'checkpoint':(0,10),'remaining':(10,67),'factorial':(10,28),
            'dino':(28,34),'logq1':(34,43),'coco':(43,49),'q025':(49,67),'reviewer33':(0,33)}
    start,end=scopes[options.scope]
    if options.list:
        for index,job in enumerate(jobs[start:end],start+1):
            print(index,*job)
        return
    OUT.mkdir(parents=True,exist_ok=True)
    SHARED.mkdir(parents=True,exist_ok=True)
    lock=(SHARED/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    budget=Budget(DATA) if options.scope!='coco' else None
    support=pd.read_csv(ROOT/'placement_inputs/support.csv')
    plan_path = OUT/'plan.json'
    if reviewer and ((plan_path.exists() and json.loads(plan_path.read_text()) != [list(job) for job in jobs])
                     or (not plan_path.exists() and (OUT/'scores.csv').exists())):
        sys.exit('Use a dedicated PLACEMENT_OUT for reviewer33')
    plan_path.write_text(json.dumps(jobs,indent=2))
    frames=[]
    prior=OUT/'scores.csv'
    if prior.is_file():
        frames.append(pd.read_csv(prior))
    for idx,job in enumerate(jobs[start:end],start+1):
        tag='_'.join(map(str,job))
        path=OUT/tag
        if job[0]=='coco':
            if (OUT/'STOP').exists() or (SHARED/'STOP').exists():sys.exit('stop requested')
            print(time.ctime(),'start',idx,len(jobs),tag,flush=True)
            with (OUT/f'{tag}.log').open('a') as log:
                subprocess.run([sys.executable,'-u',ROOT/'placement_coco.py',str(job[1]),job[3]],cwd=ROOT,
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            print(time.ctime(),'validated',idx,len(jobs),tag,flush=True)
            continue
        validated = None
        if reviewer and (path/'metrics.json').exists():
            try:
                validated = validate(path, job, budget, support)
            except (AssertionError, ValueError, KeyError, OSError, EOFError) as exc:
                print(time.ctime(), 'invalid partial result', tag, exc, flush=True)
                path.rename(OUT/f'interrupted-{tag}-{time.time_ns()}')
        for workers in (2,0):
            if (OUT/'STOP').exists() or (SHARED/'STOP').exists():sys.exit('stop requested')
            if (path/'metrics.json').exists():break
            if path.exists():path.rename(OUT/f'interrupted-{tag}-{time.time_ns()}')
            if shutil.disk_usage(OUT).free<5_000_000_000:sys.exit('Low disk space')
            args=args_for(path,*job,workers)
            print(time.ctime(),'start',idx,len(jobs),tag,workers,flush=True)
            with (OUT/f'{tag}.log').open('a') as log:
                print(json.dumps(args),file=log,flush=True)
                if subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode==0:break
        else:sys.exit('Failed twice '+tag)
        frames.append(validated if validated is not None else validate(path,job,budget,support))
        scores=pd.concat(frames,ignore_index=True).drop_duplicates(
            ['arch','method','seed','fold','label','selector'],keep='last')
        frames=[scores]
        pd.concat(frames).to_csv(OUT/'scores.tmp',index=False)
        (OUT/'scores.tmp').replace(OUT/'scores.csv')
        if not reviewer and idx in (6,10,28,34,43,67):
            from placement_summary import summaries
            old=pd.read_csv(ROOT/'placement_inputs/baselines.csv')
            summaries(pd.concat(frames,ignore_index=True),old).to_csv(OUT/'contrasts.csv',index=False)
        (path/'best_ema.pth').unlink(missing_ok=True)
        print(time.ctime(),'validated',idx,len(jobs),tag,flush=True)
    print(time.ctime(),'complete',options.scope,flush=True)
if __name__=='__main__':main()
