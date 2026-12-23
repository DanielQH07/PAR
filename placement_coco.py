"""Isolated COCO output. Reuse E8 split, transforms and training schedule."""
from pathlib import Path
import os, sys, json
import numpy as np
from sklearn.metrics import average_precision_score
root=Path(__file__).resolve().parent
data=Path(os.environ.get('PLACEMENT_DATA',root.parent/'PAR')).resolve()
sys.path.insert(0,str(root/'analysis'))
os.environ.pop('COCO_FT_LIMIT',None)
os.environ.update(COCO_FT_BS='64',COCO_FT_WORKERS='2',
                  COCO_FT_WEIGHTS=str(data/'weights_own/metaclip_b16/pytorch_model.bin'))
os.environ.setdefault('COCO_ROOT',str(root.parent/'data_coco'))
import coco_e8 as e
dest=Path(os.environ.get('PLACEMENT_OUT',root.parent/'baseline_runs/placement')).resolve()/'coco'
def run(seed,rule):
    import torch
    assert rule in ['C1','C4','C5'] and seed in [605,606]
    torch.cuda.set_per_process_memory_fraction(min(1.,17e9/torch.cuda.get_device_properties(0).total_memory))
    dest.mkdir(exist_ok=True)
    e.OUT=dest
    if not (dest/'labels.npz').exists():
        e.labels()
    tag=f'{rule}_s{seed}'
    e.finetune([seed],only=[rule])
    with np.load(dest/'labels.npz') as lab,np.load(dest/'logits_ft'/f'{tag}.npz') as logits:
        y,x=lab['y_test'],logits['test']
        assert x.shape==y.shape==(5000,80) and np.isfinite(x).all()
        assert len(logits['val'])==lab['is_val'].sum() and np.isfinite(logits['val']).all()
        score=100*average_precision_score(y,x,average='macro')
    (dest/f'{tag}.json').write_text(json.dumps(dict(seed=seed,rule=rule,mAP=score)))
    print(tag,score,flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
