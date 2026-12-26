from run import extract, CLIPVision
from data import *
from heads import refit
from metrics import ap
import csv
torch.cuda.set_per_process_memory_fraction(0.12)
torch.backends.cuda.matmul.allow_tf32=True
pt=CLIPVision((256,128))
pt.load_hf_state(torch.load(PT/'pytorch_model.bin',map_location='cpu',weights_only=True))
with open('source.csv','w') as out:
 writer=csv.writer(out)
 writer.writerow(['held_out','head','epoch','source_val_mAP'])
 for fold in FOLDS:
  d=Data.__new__(Data)
  d.coco=False
  d.fold=fold
  d.cache=Path(fold)
  d.cache.mkdir(exist_ok=True)
  frames=[]
  for split in ('train','val'):
   with (REPO/'ann'/split/'gt.csv').open() as f:
    rows=csv.reader(f)
    names=next(rows)[1:]
    assert names==list(json.loads((ROOT/'configs/upar_prompts.json').read_text()))
    records=[r for r in rows if not r[0].startswith(fold+'/')]
   frames.append(pd.DataFrame([r[1:] for r in records],index=[r[0] for r in records],columns=names).astype('float32'))
  train,val=frames
  d.y,d.val=train.values,val.values
  d.mask=train.groupby(train.index.str.split('/').str[0]).transform('max').values
  d.pi=d.y.mean(0,dtype=float)
  d.w=np.sqrt((len(train)-d.y.sum(0))/np.maximum(d.y.sum(0),1))
  d.paths=[train.index.values,val.index.values]
  torch.manual_seed(605)
  pt.cuda().eval()
  x=[]
  with torch.no_grad():
   for paths in d.paths:
    loader=torch.utils.data.DataLoader(d.dataset(paths),batch_size=128,num_workers=2)
    features=[]
    for i,batch in enumerate(loader):
     with torch.autocast('cuda',dtype=torch.bfloat16):
      features.append(pt(batch[0].cuda())[0].float().cpu())
     if i%100==0:print(fold,i,len(loader))
    x.append(torch.cat(features).numpy())
  np.savez(d.cache/'source.npz',train=x[0],val=x[1],train_paths=np.array(d.paths[0],str),val_paths=np.array(d.paths[1],str))
  for kind in ['C7','Smooth','C0']:
   pred,_,epoch,w=refit(d,[*x,x[1][:0]],kind)
   result=[fold,kind,epoch,np.nanmean(ap(d.val,pred))]
   print(result)
   np.savez(d.cache/(kind+'.npz'),val_logits=pred,weights=w)
   writer.writerow(result)
   out.flush()
