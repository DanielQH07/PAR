"""Review-budget metrics. The row exclusions refer to the checked validation CSV only."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

def partitions(frame):
    domains = frame.index.str.split('/').str[0].to_numpy()
    keep = np.ones(len(frame), dtype=bool)
    keep[[29452,29453,31572,32174,32175]]=False
    cal=[]
    for i,(p,domain) in enumerate(zip(frame.index,domains)):
        uid = hashlib.sha256(p.encode()).hexdigest()[:12]
        group='file-'+uid
        if domain=='Market1501':
            group='id-'+Path(p).name.split('_')[0]
        elif i in (29442,29443):
            group='rgb-0'
        digest=hashlib.sha256(('TCT_20261220|'+domain+'|'+group).encode()).hexdigest()
        cal.append(keep[i] and int(digest[:8],16)%2==1)
    return domains, keep, np.array(cal)

grid=np.unique(np.r_[np.geomspace(.001,1,121),.02,.2])
def rank(x):
    z=np.sort(-x)
    lo=np.searchsorted(z,-x)
    hi=np.searchsorted(z,-x,side='right')
    return lo,hi
def take(bounds,p):
    lo,hi=bounds
    return np.clip((len(lo)*p-lo)/(hi-lo),0,1)
def metric(x,y):
    lo,hi=rank(x)
    a,b=lo[y]/len(x),hi[y]/len(x)
    def auc(l,h):
        left=np.maximum(l,a)
        right=np.minimum(h,b)
        area=np.maximum(0,np.log(h/np.maximum(l,b)))
        use=right>left
        area[use]+=((right-left)[use]-a[use]*np.log(right[use]/left[use]))/(b-a)[use]
        return 100*area.mean()/np.log(h/l)
    curve=100*np.clip((grid[:,None]-a)/(b-a),0,1).mean(axis=1)
    return dict(early=auc(.001,.01),middle=auc(.01,.1),late=auc(.1,1),k2=100*take((lo,hi),.02)[y].mean(),k20=100*take((lo,hi),.2)[y].mean()),curve
cols=['early','middle','late','k2','k20']

class Budget:
    def __init__(self,root):
        self.v=pd.read_csv(root/'ann/val/gt.csv',index_col=0)
        self.dom,self.keep,self.cal=partitions(self.v)
        train=pd.read_csv(root/'ann/train/gt.csv',index_col=0)
        td=train.index.str.split('/').str[0]
        self.rare={f:train[td!=f].mean().values<.05 for f in set(self.dom)}

    def scores(self,path,fold,source):
        select=(self.dom!=fold) if source else (self.dom==fold)
        use=(self.cal if source else self.keep)[select]
        with np.load(path/('probe_val.npz' if source else 'probe.npz')) as a:
            if not np.array_equal(a['labels'],self.v.values[select]):
                raise ValueError(f'Label order mismatch in {path}')
            y=a['labels'][use].astype(bool)
            x=a['logits'][use]
        if not np.isfinite(x).all() or x.shape!=y.shape:
            raise ValueError(f'Invalid logits in {path}')
        eligible=self.rare[fold] & y.any(0) & (~y).any(0)
        rows=[dict(label=self.v.columns[j],**metric(x[:,j],y[:,j])[0])
              for j in np.flatnonzero(eligible)]
        if not rows:
            raise ValueError(f'No eligible classes in {path}')
        return pd.DataFrame(rows)
