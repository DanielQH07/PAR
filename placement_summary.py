"""Report only complete, paired blocks from the placement experiment."""
from pathlib import Path
import pandas as pd
import numpy as np
import argparse
root=Path(__file__).resolve().parent
out=root.parent/'baseline_runs/placement'
keys=['arch','seed','fold','label']
metrics=['AP','early','middle','late']
def summaries(new,old):
    assert not new.duplicated(keys+['selector','method']).any()
    old=old.rename(columns={'panel':'arch','model':'method'})
    old['arch']=old.arch.replace({'G1':'b16','E9L':'dinov3l'})
    rows=[]
    for scope in ('supported','all'):
        x=new[new.strict] if scope=='supported' else new
        y=old[old.strict] if scope=='supported' else old
        for arch,n in [('b16',3),('dinov3l',2)]:
            for pick in ('H','map','final'):
                pa=x[(x.arch==arch)&(x.selector==pick)&(x.fold=='PA100k')]
                for m in metrics:
                    t=pa.pivot(index=keys,columns='method',values=m)
                    if {'C4','C5'}<=set(t.columns):
                        d=(t.C4-t.C5).dropna()
                        if len(d)==n*(13 if scope=='supported' else 16):
                            rows.append((arch,scope,pick,'PA only C4-C5',m,len(d),d.mean()))
            base=y[y.arch==arch]
            data=x[(x.arch==arch)&(x.selector=='H')]
            combined=pd.concat([base,data]).drop_duplicates(keys+['method'],keep='last')
            for m in metrics:
                t=combined.pivot(index=keys,columns='method',values=m)
                for name,c in [('mass',{'C4':.5,'C18':.5,'C19':-.5,'C5':-.5}),
                               ('targets',{'C4':.5,'C19':.5,'C18':-.5,'C5':-.5}),
                               ('mass x targets',{'C4':1,'C18':-1,'C19':-1,'C5':1}),
                               ('q=.75 interaction',{'C4':1,'C1':-1,'C5':-1,'C2':1}),
                               ('q=1 interaction',{'LogQ1':1,'C1':-1,'C6':-1,'C2':1}),
                               ('q=.25 to .5 interaction',{'C1':1,'LogQ025':-1,'C2':-1,'ExampleQ025':1})]:
                    if set(c)<=set(t.columns):
                        d=t[list(c)].dropna().dot(pd.Series(c))
                        # Do not mix a partial PA rerun into historical full-panel contrasts.
                        if ('C4' in c and len(data[data.method.isin(['C4','C5'])])!=2*n*(13 if scope=='supported' else 16)):continue
                        if len(d)==n*(38 if scope=='supported' else 51):
                            rows.append((arch,scope,'H',name,m,len(d),d.mean()))
    return pd.DataFrame(rows,columns=['arch','scope','selector','contrast','metric','n','delta'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scores', nargs='*', type=Path, default=[out/'scores.csv'])
    parser.add_argument('--output', type=Path, default=out/'contrasts.csv')
    args=parser.parse_args()
    old=pd.read_csv(root/'placement_inputs/baselines.csv')
    data=pd.concat([pd.read_csv(path) for path in args.scores],ignore_index=True)
    df=summaries(data,old)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.output,index=False)
    print(df.query("metric=='AP'").to_string(index=False))
