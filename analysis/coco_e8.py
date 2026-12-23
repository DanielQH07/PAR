"""E8: does the threshold story hold outside PAR?  MS-COCO 2017, 80 image-level labels, frozen MetaCLIP B/16.

  python -I analysis/coco_e8.py labels                 -> runs/coco_e8/labels.npz
  python -I analysis/coco_e8.py features               -> runs/coco_e8/feats_{train,val}.npy   (GPU, small)
  python -I analysis/coco_e8.py train --seeds 5        -> runs/coco_e8/logits/{cfg}_s{seed}.npz (CPU)
  python -I analysis/coco_e8.py audit                  -> runs/coco_e8/audit.csv, flood.csv, summary.md

Protocol (fixed before any result): train2017 is split 90/10 by a fixed permutation into train / source-val;
val2017 (5k) is the test set and is never used to choose anything except the diagnostic attr_oracle.
A linear head on frozen pooled CLS features is trained with exactly the per-attribute loss coefficients
(A1, B1, A0, B0) that train.py builds for each configuration (src/tct.py), last epoch kept (no selection).
Thresholds: fixed 0.5 / per-attribute on source-val (coordinate ascent on H, the PAR scorer) / test oracle.
Caveat: no domain shift and no backbone fine-tuning, so this tests the head-level claims (implied threshold,
flood prediction, ranking collapse), not the representation effects (C7 vs C12all, cRT).
"""
import argparse
import functools
import json
import os
import sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'analysis'), str(ROOT / 'src')]
import tct  # noqa: E402

DATA = Path(os.environ.get('COCO_ROOT', ROOT.parent / 'data_coco'))  # holds train2017/, val2017/, annotations/
LOGDIR = os.environ.get('COCO_LOGDIR', 'logits')
OUT = ROOT / 'runs/coco_e8'
EPS = 0.1


def labels():
    out = {}
    for split in ('train2017', 'val2017'):
        js = json.load(open(DATA / f'annotations/instances_{split}.json'))
        cats = sorted(c['id'] for c in js['categories'])
        names = {c['id']: c['name'] for c in js['categories']}
        col = {c: i for i, c in enumerate(cats)}
        ids = sorted(im['id'] for im in js['images'])
        row = {i: k for k, i in enumerate(ids)}
        y = np.zeros((len(ids), len(cats)), np.uint8)
        for a in js['annotations']:
            y[row[a['image_id']], col[a['category_id']]] = 1
        fn = {im['id']: im['file_name'] for im in js['images']}
        out[split] = (np.array([f'{split}/{fn[i]}' for i in ids]), y)
        out['names'] = np.array([names[c] for c in cats])
    f_tr, y_tr = out['train2017']
    perm = np.random.default_rng(2027).permutation(len(f_tr))
    is_val = np.zeros(len(f_tr), bool)
    is_val[perm[: len(f_tr) // 10]] = True
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'labels.npz', names=out['names'], f_train=f_tr, y_train=y_tr, is_val=is_val,
             f_test=out['val2017'][0], y_test=out['val2017'][1])
    pi = y_tr[~is_val].mean(0)
    print('train', (~is_val).sum(), 'source-val', is_val.sum(), 'test', len(out['val2017'][1]))
    print('labels with prior < 0.28% / 1.9% / 5%:', (pi < .0028).sum(), (pi < .019).sum(), (pi < .05).sum())


class Ims:
    """COCO image -> 224x224 centre crop, CLIP normalisation (module level so DataLoader workers can pickle it)."""

    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        from clip_vit import CLIP_MEAN, CLIP_STD
        im = Image.open(DATA / self.files[i]).convert('RGB')
        w, h = im.size
        s = 224 / min(w, h)
        im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - 224) // 2, (h - 224) // 2
        x = torch.from_numpy(np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32) / 255).permute(2, 0, 1)
        return (x - torch.tensor(CLIP_MEAN)[:, None, None]) / torch.tensor(CLIP_STD)[:, None, None]


def features(batch=128):
    import torch
    from torch.utils.data import DataLoader
    from clip_vit import CLIPVision

    torch.cuda.set_per_process_memory_fraction(0.12)  # share the GPU with the E9 queue (~19.4 GB)
    lab = np.load(OUT / 'labels.npz')
    model = CLIPVision((224, 224), embed=512)
    st = torch.load(ROOT / 'weights_own/metaclip_b16/pytorch_model.bin', map_location='cpu', weights_only=True)
    model.load_hf_state({k: v.float() for k, v in st.items()})
    model = model.cuda().eval().half()
    for split, files in (('test', lab['f_test']), ('train', lab['f_train'])):
        if (OUT / f'feats_{split}.npy').exists() or not (DATA / files[-1]).exists():
            print('skip', split, flush=True)
            continue
        dl = DataLoader(Ims(files), batch_size=batch, num_workers=6)
        feats = []
        with torch.no_grad():
            for k, x in enumerate(dl):
                feats.append(model(x.cuda().half())[0].float().cpu().numpy().astype(np.float16))
                if k % 100 == 0:
                    print(split, k * batch, '/', len(files), flush=True)
        np.save(OUT / f'feats_{split}.npy', np.concatenate(feats))
    print('peak MiB', torch.cuda.max_memory_allocated() // 2 ** 20)


def configs(pi, extra=False):
    """name -> (A1, B1, A0, B0) per attribute; weights from training-split counts as in train.py (scope 'all')."""
    w = lambda q: ((1 - pi) / pi) ** q
    c = {'C0': tct.coefficients(w(0), 0.0, 'target'),
         'C1': tct.coefficients(w(.5), EPS, 'target'),
         'C2': tct.coefficients(w(.5), EPS, 'hard'),
         'C3': tct.coefficients(w(.5), 0.0, 'hard'),
         'C4': tct.coefficients(w(.75), EPS, 'target'),
         'C5': tct.coefficients(w(.75), EPS, 'hard'),
         'C4q1': tct.coefficients(w(1), EPS, 'target'),
         'C5q1': tct.coefficients(w(1), EPS, 'hard'),
         'C7': tct.coefficients(w(.5), EPS, 'target', 0.38)}
    tau7 = tct.tau_eff(*c['C7'])
    c['C8c'] = tct.coefficients(tct.tct_weight(tct.tct_tau(pi, .75)), EPS, 'hard')
    c['C12all'] = tct.coefficients(tct.tct_weight(tau7), EPS, 'hard')
    w16, t16 = tct.matched_neg_target(w(.5), tau7, EPS)
    tp = 1 - EPS / 2
    c['C16'] = (w16 * tp, w16 * (1 - tp), t16, 1 - t16)
    for k in ('C12all', 'C16'):
        assert np.allclose(tct.tau_eff(*c[k]), tau7), k
    if extra:  # label-smoothing sweep of the flood boundary w >= 2/eps - 1, and ASL (no closed form)
        c = {}
        for q in (.75, 1):
            for e in (.05, .1, .15, .2):
                c[f'T{q:g}e{e:g}'] = tct.coefficients(w(q), e, 'target')
        c['ASL'] = tct.coefficients(w(0), 0.0, 'target')  # placeholder: tau stored as NaN
    return c


def train(seeds, epochs=40, bs=1024, lr=1e-3, only=None):
    import torch
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 8)))
    lab = np.load(OUT / 'labels.npz')
    X = np.load(OUT / 'feats_train.npy').astype(np.float32)
    Xt = torch.from_numpy(np.load(OUT / 'feats_test.npy').astype(np.float32))
    y, v = lab['y_train'].astype(np.float32), lab['is_val']
    pi = np.clip(y[~v].mean(0), 1e-4, 1 - 1e-4)
    Xtr, ytr, Xv = torch.from_numpy(X[~v]), torch.from_numpy(y[~v]), torch.from_numpy(X[v])
    (OUT / LOGDIR).mkdir(exist_ok=True)
    for name, coef in configs(pi, LOGDIR != 'logits').items():
        if only and name not in only:
            continue
        A1, B1, A0, B0 = (torch.tensor(a, dtype=torch.float32) for a in coef)
        for s in seeds:
            f = OUT / LOGDIR / f'{name}_s{s}.npz'
            if f.exists():
                continue
            g = torch.Generator().manual_seed(s)
            head = torch.nn.Linear(X.shape[1], y.shape[1])
            with torch.no_grad():
                head.weight.normal_(0, 0.01, generator=g)
                head.bias.copy_(torch.from_numpy(np.log(pi / (1 - pi))))  # prior init, as train.py
            opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
            steps = epochs * (len(Xtr) // bs)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
            for _ in range(epochs):
                for idx in torch.randperm(len(Xtr), generator=g)[: (len(Xtr) // bs) * bs].view(-1, bs):
                    z, yy = head(Xtr[idx]), ytr[idx]
                    a, b = torch.where(yy > .5, A1, A0), torch.where(yy > .5, B1, B0)
                    if name == 'ASL':  # Ridnik et al. ICCV 2021: gamma+ 0, gamma- 4, clip 0.05
                        pr = torch.sigmoid(z)
                        pm = (pr - 0.05).clamp(min=0)
                        loss = (yy * torch.nn.functional.softplus(-z)
                                - (1 - yy) * pm.pow(4) * torch.log((1 - pm).clamp(min=1e-8))).sum(1).mean() / yy.shape[1]
                    else:
                        loss = (a * torch.nn.functional.softplus(-z) + b * torch.nn.functional.softplus(z)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sch.step()
            with torch.no_grad():
                np.savez(f, val=head(Xv).numpy(), test=head(Xt).numpy(), tau=np.full(len(pi), np.nan) if name == 'ASL' else tct.tau_eff(*coef))
            print(name, s, 'done', flush=True)


def _seed_worker(base, w):
    np.random.seed(base + w)


class ImsAug(Ims):
    """train view: random horizontal flip on top of the centre crop"""

    def __getitem__(self, i):
        x = super().__getitem__(i)
        return x.flip(-1) if np.random.rand() < 0.5 else x


def finetune(seeds, only=None, epochs=2, bs=int(os.environ.get('COCO_FT_BS', 64)), lr_bb=1e-5, lr_head=1e-3):
    """P2: end-to-end MetaCLIP B/16 + linear head on COCO, same (A1, B1, A0, B0) as E8. Logits -> logits_ft/."""
    import torch
    from torch.utils.data import DataLoader
    from clip_vit import CLIPVision
    lab = np.load(OUT / 'labels.npz')
    y, v = lab['y_train'].astype(np.float32), lab['is_val']
    pi = np.clip(y[~v].mean(0), 1e-4, 1 - 1e-4)
    od = OUT / 'logits_ft'
    od.mkdir(exist_ok=True)
    ftr, ytr = lab['f_train'][~v], torch.from_numpy(y[~v])
    lim = int(os.environ.get('COCO_FT_LIMIT', 0)) or None  # smoke test only
    ftr, ytr = ftr[:lim], ytr[:lim]
    od = od if lim is None else OUT / 'logits_ft_smoke'
    od.mkdir(exist_ok=True)
    for name, coef in configs(pi).items():
        if only and name not in only:
            continue
        A1, B1, A0, B0 = (torch.tensor(a, dtype=torch.float32, device='cuda') for a in coef)
        for s in seeds:
            f = od / f'{name}_s{s}.npz'
            if f.exists():
                continue
            torch.manual_seed(s)
            np.random.seed(s)
            model = CLIPVision((224, 224), embed=512)
            st = torch.load(Path(os.environ.get('COCO_FT_WEIGHTS', ROOT / 'weights_own/metaclip_b16/pytorch_model.bin')), map_location='cpu', weights_only=True)
            model.load_hf_state({k: v_.float() for k, v_ in st.items()})
            head = torch.nn.Linear(768, y.shape[1])  # post-LN CLS, as the E8 features
            with torch.no_grad():
                head.weight.normal_(0, 0.01)
                head.bias.copy_(torch.from_numpy(np.log(pi / (1 - pi))))
            model, head = model.cuda().train(), head.cuda()
            opt = torch.optim.AdamW([{'params': model.parameters(), 'lr': lr_bb},
                                     {'params': head.parameters(), 'lr': lr_head}], weight_decay=0.05)
            idx = np.arange(len(ftr))
            steps = epochs * (len(idx) // bs)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_bb, lr_head], total_steps=steps, pct_start=0.05)
            for ep in range(epochs):
                order = np.random.permutation(idx)[: (len(idx) // bs) * bs]
                dl = DataLoader(ImsAug(ftr[order]), batch_size=bs, num_workers=int(os.getenv("COCO_FT_WORKERS", "12")), drop_last=True,
                                worker_init_fn=functools.partial(_seed_worker, s * 100 + ep * 10))
                for k, x in enumerate(dl):
                    yy = ytr[order[k * bs:(k + 1) * bs]].cuda()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        z = head(model(x.cuda(non_blocking=True))[0]).float()
                    a, b = torch.where(yy > .5, A1, A0), torch.where(yy > .5, B1, B0)
                    loss = (a * torch.nn.functional.softplus(-z) + b * torch.nn.functional.softplus(z)).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sch.step()
                    if k % 200 == 0:
                        print(name, s, 'ep', ep, k, '/', len(dl), f'{loss.item():.4f}', flush=True)
            model.eval()
            out = {}
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                for split, files in (('val', lab['f_train'][v][:lim]), ('test', lab['f_test'][:lim])):
                    zs = [head(model(x.cuda())[0]).float().cpu().numpy()
                          for x in DataLoader(Ims(files), batch_size=2 * bs, num_workers=int(os.getenv("COCO_FT_WORKERS", "12")))]
                    out[split] = np.concatenate(zs)
            np.savez(f, val=out['val'], test=out['test'], tau=tct.tau_eff(*coef))
            print(name, s, 'done', flush=True)
            del model, head, opt
            torch.cuda.empty_cache()


def audit():
    import pandas as pd
    from sklearn.metrics import average_precision_score
    import threshold_audit as ta
    lab = np.load(OUT / 'labels.npz')
    y, v, yt = lab['y_train'], lab['is_val'], lab['y_test']
    yv, pi = y[v], np.clip(y[~v].mean(0), 1e-4, 1 - 1e-4)
    rows, flood = [], []
    for f in sorted((OUT / LOGDIR).glob('*.npz')):
        name, s = f.stem.rsplit('_s', 1)
        d = np.load(f)
        zv, zt, tau = d['val'], d['test'], d['tau']
        vs = ta.make(zv, yv, np.zeros(len(yv)))
        n = zt.shape[1]
        thr = {'fixed': np.zeros(n), 'attr_val': ta.coordinate_ascent(vs, n),
               'attr_oracle': ta.coordinate_ascent(ta.make(zt, yt, np.zeros(len(yt))), n)}
        ok = (yt.sum(0) > 0)
        mAP = 100 * np.mean([average_precision_score(yt[:, j], zt[:, j]) for j in np.where(ok)[0]])
        for k, t in thr.items():
            H, mA, F1 = ta.heldout(zt, yt, 'COCO', t)
            pred = zt > t
            tp, fp, fn = (pred & (yt > 0)).sum(0), (pred & (yt == 0)).sum(0), (~pred & (yt > 0)).sum(0)
            cf1 = 100 * np.mean((2 * tp / np.maximum(2 * tp + fp + fn, 1))[ok])
            rows.append(dict(config=name, seed=s, strategy=k, H=100 * H, mA=100 * mA, F1=100 * F1, CF1=cf1, mAP=mAP))
        rate = (zt > 0).mean(0)
        for j in range(n):
            flood.append(dict(config=name, seed=s, attr=lab['names'][j], prior=pi[j], tau=tau[j],
                              predicted=bool(tau[j] <= 0), pos_rate_test=rate[j], flooded=bool(rate[j] > 0.95)))
        print(name, s, ' '.join(f"{r['strategy']}={r['H']:.2f}" for r in rows[-3:]), f'mAP={mAP:.2f}', flush=True)
    df, fl = pd.DataFrame(rows), pd.DataFrame(flood)
    sfx = '' if LOGDIR == 'logits' else '_' + LOGDIR
    df.to_csv(OUT / f'audit{sfx}.csv', index=False)
    fl.to_csv(OUT / f'flood{sfx}.csv', index=False)
    t = df.groupby(['config', 'strategy']).H.agg(['mean', 'std']).unstack()
    t.columns = [f'{a}_{b}' for a, b in t.columns]
    t['mAP'] = df.groupby('config').mAP.mean()
    rng = {k: t[f'mean_{k}'].max() - t[f'mean_{k}'].min() for k in ('fixed', 'attr_val', 'attr_oracle')}
    fs = fl.groupby(['config', 'seed']).apply(lambda g: pd.Series(dict(
        predicted=g.predicted.sum(), flooded=g.flooded.sum(), hit=(g.predicted & g.flooded).sum(),
        missed=(~g.predicted & g.flooded).sum()))).groupby('config').mean()
    txt = ['# E8 COCO (tự sinh bởi analysis/coco_e8.py audit)\n', t.sort_values('mean_attr_val', ascending=False).round(2).to_string(),
           '\nKhoảng chênh H giữa các cấu hình: ' + ', '.join(f'{k} {r:.2f}' for k, r in rng.items()),
           '\n\n## Flood (trung bình qua seed; flooded = >95% ảnh test đoán positive)\n', fs.round(2).to_string()]
    (OUT / f'summary{sfx}.md').write_text('\n'.join(txt) + '\n')
    print('\n'.join(txt))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['labels', 'features', 'train', 'audit', 'finetune'])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    {'labels': labels, 'features': features, 'audit': audit,
     'train': lambda: train(range(605, 605 + a.seeds), only=a.only),
     'finetune': lambda: finetune(range(605, 605 + a.seeds), only=a.only)}[a.cmd]()
