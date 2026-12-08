"""Stage A of the sink-aware readout: frozen per-layer sink stats, domain / layer probes, verdict.json."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from train import DOMAINS, Images, PARPlus, read_rows

CLIP_ARCHS = ('b16', 'l14', 'h14', 'mc2b', 'mc2l')
PE_ARCHS = ('pe', 'pel', 'dinov3')
FINE = ('Accessory-Glasses-Normal', 'Accessory-Glasses-Sun', 'Accessory-Hat',
        'Hair-Length-Short', 'Hair-Length-Long', 'Hair-Length-Bald')
FEATS = ('cls', 'body', 'sink')


# ---------------------------------------------------------------- backbone walk with taps and attention

def default_taps(depth):
    """Every depth/8 blocks (1-based), the pre-registered L/2 and 3L/4, and the last block."""
    step = max(1, depth // 8)
    return sorted(set(range(step, depth + 1, step)) | {depth // 2, 3 * depth // 4, depth})


def clip_attention(layer, x):
    """Softmax attention of a clip_vit.EncoderLayer over its input x (it runs fused SDPA). (B, H, T, T)."""
    b, t, w = x.shape
    h = layer.layer_norm1(x)
    q, k = (proj(h).view(b, t, layer.heads, w // layer.heads).transpose(1, 2) for proj in (layer.q_proj, layer.k_proj))
    return torch.softmax(q.float() @ k.float().transpose(-1, -2) / math.sqrt(w // layer.heads), -1)


def pool_attention(vision, x):
    """Latent-query attention of timm AttentionPoolLatent over the final tokens; None without attn_pool."""
    pool = getattr(vision.m, 'attn_pool', None)
    if pool is None:
        return None
    h = vision.post_layernorm(x)
    if pool.pos_embed is not None:
        h = h + pool.pos_embed.unsqueeze(0).to(h.dtype)
    b, n, _ = h.shape
    q = pool.q(pool.latent.expand(b, -1, -1)).reshape(b, pool.latent_len, pool.num_heads, pool.head_dim).transpose(1, 2)
    k = pool.kv(h).reshape(b, n, 2, pool.num_heads, pool.head_dim).permute(2, 0, 3, 1, 4)[0]
    q, k = pool.q_norm(q), pool.k_norm(k)
    return torch.softmax((q.float() * pool.scale) @ k.float().transpose(-1, -2), -1)


class Walker:
    """Runs a CLIPVision / TimmPEVision block by block; returns {block: (input, output, attention)}."""

    def __init__(self, vision, arch, taps):
        self.vision, self.arch, self.taps = vision, arch, set(taps)
        self.captured = None
        if arch in PE_ARCHS:
            for i in self.taps:  # non-fused path -> the softmaxed attention goes through attn_drop
                attn = vision.layers[i - 1].attn
                attn.fused_attn = False
                attn.attn_drop.register_forward_hook(self._grab)
        self.prefix = 1 if arch in CLIP_ARCHS else vision.m.num_prefix_tokens

    def _grab(self, _module, _inputs, output):
        self.captured = output.detach()

    @torch.no_grad()
    def __call__(self, pixels):
        v, out = self.vision, {}
        x = v.tokens(pixels, 0)  # embeddings (+ RoPE tables for PE)
        for i, layer in enumerate(v.layers, 1):
            x_in = x
            if self.arch in CLIP_ARCHS:
                attn = clip_attention(layer, x) if i in self.taps else None
                x = layer(x)
            else:
                self.captured = None
                x = layer(x, rope=v._rope)
                attn = self.captured
            if i in self.taps:
                out[i] = (x_in.float(), x.float(), attn.float())
        self.final = x
        return out


def sink_mask(patches, k):
    """Per image: norm > mean + k * std over its patch tokens. patches (B, N, D) -> bool (B, N)."""
    n = patches.norm(dim=-1)
    return n > n.mean(1, keepdim=True) + k * n.std(1, keepdim=True)


def uniform_patches(pixels, patch, n):
    """Patches constant in every channel (letterbox padding: one constant per channel). (B, 3, H, W) -> bool (B, n)."""
    b, c = pixels.shape[:2]
    tiles = pixels.unfold(2, patch, patch).unfold(3, patch, patch)  # B, C, gh, gw, p, p
    std = tiles.reshape(b, c, -1, patch * patch).std(-1)  # per channel, over the patch pixels
    return (std.amax(1) < 1e-4)[:, :n]


def share_on(attn_rows, mask):
    """Share of attention rows (..., N) that lands on mask (B, N), normalised over the N patch keys."""
    m = mask.float().view(mask.shape[0], *([1] * (attn_rows.dim() - 2)), mask.shape[1])
    return (attn_rows * m).sum(-1) / attn_rows.sum(-1).clamp(min=1e-12)


def layer_stats(x_in, x_out, attn, prefix, k, uniform):
    """Sink statistics and the three pooled features for one tapped block. Returns (stats of (B,) tensors, feats)."""
    patches = x_out[:, prefix:]
    sinks = sink_mask(patches, k)
    keep = ~sinks & ~uniform
    keep = torch.where(keep.any(1, keepdim=True), keep, ~sinks)  # an all-padding image keeps its non-sink tokens
    body = (patches * keep[..., None]).sum(1) / keep.sum(1, keepdim=True).clamp(min=1)
    top = patches.norm(dim=-1).argmax(1)
    has = sinks.any(1)
    sink_feat = torch.where(has[:, None], (patches * sinks[..., None]).sum(1) / sinks.sum(1, keepdim=True).clamp(min=1),
                            patches[torch.arange(len(patches)), top])
    read = sink_mask(x_in[:, prefix:], k)  # the tokens this block's attention reads
    a = attn.mean(1)[:, :, prefix:]  # mean over heads; patch keys only
    unit = torch.nn.functional.normalize(patches, dim=-1)
    n = unit.shape[1]
    cos = ((unit @ unit.transpose(1, 2)).sum((1, 2)) - n) / (n * (n - 1))
    norms = patches.norm(dim=-1)
    stats = {'sink_frac': sinks.float().mean(1),
             'cls_attn_on_sinks': share_on(a[:, 0], read),
             'patch_attn_on_sinks': share_on(a[:, prefix:], read).mean(-1),
             'sinks_on_uniform': (sinks & uniform).sum(1) / sinks.sum(1).clamp(min=1),
             'uniform_frac': uniform.float().mean(1),
             'patch_cosine': cos,
             'norm_ratio': norms.max(1).values / norms.median(1).values}
    return stats, {'cls': x_out[:, 0], 'body': body, 'sink': sink_feat}


def image_geometry(rows, root):
    out = []
    for r in rows:
        with Image.open(Path(root) / r[0]) as im:
            w, h = im.size
        out.append((h, w, h / w, math.log(h), math.log(w)))
    return np.asarray(out, dtype=np.float32)


def extract(args, names, rows, device):
    size = tuple(args.size)
    model = PARPlus(size, 'linear', arch=args.arch)
    weights = args.weights if args.weights.is_file() else args.weights / 'pytorch_model.bin'
    model.vision.load_hf_state({k: v.float() for k, v in torch.load(weights, map_location='cpu', weights_only=True).items()})
    vision = model.vision.to(device).eval()
    depth = len(vision.layers)
    taps = args.taps or default_taps(depth)
    walker = Walker(vision, args.arch, taps)
    patch = 14 if args.arch in ('l14', 'h14', 'mc2l', 'pel') else 16
    grid = (size[0] // patch) * (size[1] // patch)
    loader = DataLoader(Images(rows, args.image_root, size), batch_size=args.batch_size, num_workers=args.workers,
                        multiprocessing_context='spawn' if args.workers else None)  # shared-server RAM, as train.py
    stats = {t: {} for t in taps}
    pool_share = []
    feats = {f'{f}_{t}': [] for t in taps for f in FEATS}
    amp = torch.autocast('cuda', torch.bfloat16) if device.type == 'cuda' else torch.autocast('cpu', enabled=False)
    for pixels, _, _ in loader:
        pixels = pixels.to(device)
        with torch.no_grad(), amp:
            out = walker(pixels)
            pa = pool_attention(vision, walker.final) if args.arch in PE_ARCHS else None
        uniform = uniform_patches(pixels, patch, grid)
        for t, (x_in, x_out, a) in out.items():
            s, f = layer_stats(x_in, x_out, a, walker.prefix, args.k, uniform)
            for key, val in s.items():
                stats[t].setdefault(key, []).append(val.float().cpu().numpy())
            for key, val in f.items():
                feats[f'{key}_{t}'].append(val.cpu().numpy().astype(np.float16))
        if pa is not None:  # pooling reads the final tokens: sinks of the final block's output
            final_sinks = sink_mask(walker.final.float()[:, walker.prefix:], args.k)
            pool_share.append(share_on(pa.float().mean(1)[:, :, walker.prefix:], final_sinks).mean(-1).cpu().numpy())
    stats = {t: {k: np.concatenate(v) for k, v in s.items()} for t, s in stats.items()}
    feats = {k: np.concatenate(v) for k, v in feats.items()}
    extra = {'pool_attn_on_sinks': np.concatenate(pool_share)} if pool_share else {}
    labels = np.asarray([r[1:] for r in rows], dtype=np.float32)
    domains = np.asarray([DOMAINS.index(r[0].split('/')[0]) for r in rows])
    np.savez(args.out / 'features.npz', labels=labels, domains=domains, taps=np.asarray(taps), depth=depth,
             names=np.asarray(names), geometry=image_geometry(rows, args.image_root), meta=json.dumps(meta(args, taps)),
             **feats, **extra, **{f'stat_{k}_{t}': v for t, s in stats.items() for k, v in s.items()})


def meta(args, taps):
    return {'arch': args.arch, 'size': list(args.size), 'k': args.k, 'taps': [int(t) for t in taps],
            'per_domain': args.per_domain, 'seed': args.seed, 'weights': str(args.weights)}


# ---------------------------------------------------------------- probes

def standardise(train, test):
    mu, sd = train.mean(0), train.std(0) + 1e-6
    return (train - mu) / sd, (test - mu) / sd


def fit_linear(x, y, mask=None, classes=None, wd=1e-3, steps=200, device='cpu'):
    """Full-batch L-BFGS linear probe. classes=None: multi-label sigmoid with a label mask; else softmax over classes."""
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    lin = torch.nn.Linear(x.shape[1], classes or y.shape[1]).to(device)
    yt = torch.as_tensor(y, device=device)
    mt = None if mask is None else torch.as_tensor(mask, dtype=torch.float32, device=device)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=steps, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        z = lin(x)
        if classes:
            loss = torch.nn.functional.cross_entropy(z, yt.long())
        else:
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, yt.float(), reduction='none') * mt).sum()
            loss = loss / mt.sum().clamp(min=1)
        loss = loss + wd * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lin


def domain_probe(x, domains, folds=5, seed=0, device='cpu'):
    order = np.random.default_rng(seed).permutation(len(x))
    correct = 0
    for f in range(folds):
        test = order[f::folds]
        train = np.setdiff1d(order, test)
        a, b = standardise(x[train].astype(np.float32), x[test].astype(np.float32))
        lin = fit_linear(a, domains[train], classes=len(DOMAINS), device=device)
        with torch.no_grad():
            pred = lin(torch.as_tensor(b, device=device)).argmax(1).cpu().numpy()
        correct += (pred == domains[test]).sum()
    return correct / len(x)


def auc(score, y):
    """Rank AUC (ties averaged); nan if one class is missing."""
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def balanced_acc(score, y):
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float('nan')
    p = score > 0
    return 0.5 * (p[pos].mean() + (~p[neg]).mean())


def lodo_scores(x, labels, domains, annotated, device='cpu'):
    """{held-out domain index: (logits on that domain (n, 40))}, probe trained on the other two domains."""
    out = {}
    for d in range(len(DOMAINS)):
        tr, te = domains != d, domains == d
        a, b = standardise(x[tr].astype(np.float32), x[te].astype(np.float32))
        lin = fit_linear(a, labels[tr], mask=annotated[domains[tr]], device=device)
        with torch.no_grad():
            out[d] = lin(torch.as_tensor(b, device=device)).cpu().numpy()
    return out


def summarise(scores, labels, domains, annotated, names):
    fine = [names.index(n) for n in FINE if n in names]
    res = {}
    for d, z in scores.items():
        y = labels[domains == d]
        cols = [j for j in range(len(names)) if annotated[d, j]]
        a = {j: auc(z[:, j], y[:, j]) for j in cols}
        b = {j: balanced_acc(z[:, j], y[:, j]) for j in cols}
        res[DOMAINS[d]] = {'auc_fine': float(np.nanmean([a[j] for j in fine if j in a])),
                           'auc_all': float(np.nanmean(list(a.values()))),
                           'mA_fine': float(np.nanmean([b[j] for j in fine if j in b])),
                           'mA_all': float(np.nanmean(list(b.values())))}
    return res


def bootstrap_gain(z_tap, z_last, y, cols, n=500, seed=0):
    """95% CI of mean-AUC(tap) - mean-AUC(last) over cols, resampling held-out images."""
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        g = [auc(z_tap[idx, j], y[idx, j]) - auc(z_last[idx, j], y[idx, j]) for j in cols]
        g = [v for v in g if not np.isnan(v)]
        if g:
            gains.append(np.mean(g))
    if not gains:
        return None
    return float(np.mean(gains)), float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))


def analyse(args, device):
    z = np.load(args.out / 'features.npz')
    taps, names, depth = [int(t) for t in z['taps']], [str(n) for n in z['names']], int(z['depth'])
    labels, domains = z['labels'], z['domains']
    annotated = z['annotated'] if 'annotated' in z.files else np.stack([labels[domains == d].sum(0) > 0 for d in range(3)])
    fine = [names.index(n) for n in FINE if n in names]
    report = {'meta': json.loads(str(z['meta'])), 'taps': taps, 'depth': depth, 'n_images': int(len(labels)),
              'layers': {}}
    report['domain_acc_geometry'] = float(domain_probe(z['geometry'], domains, device=device))
    if 'pool_attn_on_sinks' in z.files:
        report['pool_attn_on_sinks'] = float(np.nanmean(z['pool_attn_on_sinks']))
    body_scores = {}
    for t in taps:
        row = {k[len('stat_'):-len(f'_{t}')]: float(np.nanmean(z[k])) for k in z.files
               if k.startswith('stat_') and k.endswith(f'_{t}')}
        row['domain_acc'] = {f: float(domain_probe(z[f'{f}_{t}'], domains, device=device)) for f in FEATS}
        row['lodo'] = {}
        for f in ('cls', 'body'):
            s = lodo_scores(z[f'{f}_{t}'], labels, domains, annotated, device=device)
            row['lodo'][f] = summarise(s, labels, domains, annotated, names)
            if f == 'body':
                body_scores[t] = s
        report['layers'][t] = row
        print(f'layer {t}: sinks {row["sink_frac"]:.3f} (on padding {row["sinks_on_uniform"]:.2f}), '
              f'CLS attn on sinks {row["cls_attn_on_sinks"]:.2f}, domain acc sink/body/cls '
              f'{row["domain_acc"]["sink"]:.3f}/{row["domain_acc"]["body"]:.3f}/{row["domain_acc"]["cls"]:.3f}, '
              f'fine AUC body ' + ' '.join(f'{v["auc_fine"]:.3f}' for v in row['lodo']['body'].values()), flush=True)
    # signal 3 inputs: pre-registered taps vs the last one, body features, bootstrap over held-out images
    last = taps[-1]
    report['layer_gain'] = {}
    for t in sorted({nearest(taps, depth // 2), nearest(taps, 3 * depth // 4)} - {last}):
        report['layer_gain'][t] = {}
        for d in range(len(DOMAINS)):
            y = labels[domains == d]
            cols = [j for j in fine if annotated[d, j]]
            report['layer_gain'][t][DOMAINS[d]] = bootstrap_gain(body_scores[t][d], body_scores[last][d], y, cols,
                                                                 n=args.bootstrap)
    report['signals'] = signals(report, args)
    (args.out / 'verdict.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report['signals'], indent=1))
    return report


def nearest(taps, target):
    return min(taps, key=lambda t: abs(t - target))


def signals(report, args):
    layers, last, depth = report['layers'], report['taps'][-1], report['depth']
    late = [t for t in report['taps'] if t > depth // 2]
    readout = report.get('pool_attn_on_sinks')
    s1 = [t for t in late if layers[t]['sink_frac'] <= args.max_sink_frac
          and layers[t]['cls_attn_on_sinks'] >= args.min_attn_share]
    pool_ok = readout is not None and readout >= args.min_attn_share and layers[last]['sink_frac'] <= args.max_sink_frac
    sig1 = {'status': 'pass' if s1 or pool_ok else 'fail', 'cls_layers': s1, 'pool_attn_on_sinks': readout}
    d = layers[last]['domain_acc']
    geo = report.get('domain_acc_geometry', 0.0)
    gap = d['sink'] - d['body']
    if d['body'] >= args.ceiling or geo >= args.ceiling:
        status2 = 'undetermined'
    else:
        status2 = 'pass' if gap >= args.min_domain_gap else 'fail'
    sig2 = {'status': status2, 'layer': last, 'sink': d['sink'], 'body': d['body'], 'gap': gap, 'geometry': geo}
    winners = {}
    for t, per in report.get('layer_gain', {}).items():
        wins = [h for h, ci in per.items() if ci is not None and ci[1] > 0]
        if len(wins) >= 2:
            winners[t] = wins
    sig3 = {'status': 'pass' if winners else 'fail', 'winners': winners, 'compared': list(report.get('layer_gain', {}))}
    passed = sum(s['status'] == 'pass' for s in (sig1, sig2, sig3))
    return {'signal1_sinks': sig1, 'signal2_domain': sig2, 'signal3_layers': sig3, 'go': passed >= 2, 'passed': passed}


def sample_rows(rows, per_domain, seed):
    rng = np.random.default_rng(seed)
    out = []
    for d in DOMAINS:
        idx = [i for i, r in enumerate(rows) if r[0].split('/')[0] == d]
        out += [rows[i] for i in sorted(rng.choice(idx, min(per_domain, len(idx)), replace=False))]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arch', choices=CLIP_ARCHS + PE_ARCHS, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--size', type=int, nargs=2, default=(256, 128))
    p.add_argument('--train-csv', type=Path, default=Path('ann/train/gt.csv'))
    p.add_argument('--image-root', type=Path, default=Path('images'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--per-domain', type=int, default=3000, help='images per source dataset (probes need ~2-3k)')
    p.add_argument('--taps', type=int, nargs='*', default=None, help='1-based blocks; default every depth/8, L/2, 3L/4, L')
    p.add_argument('--k', type=float, default=3.0, help='sink: norm > mean + k * std within the image')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--bootstrap', type=int, default=500)
    p.add_argument('--max-sink-frac', type=float, default=0.05)
    p.add_argument('--min-attn-share', type=float, default=0.25)
    p.add_argument('--min-domain-gap', type=float, default=0.05)
    p.add_argument('--ceiling', type=float, default=0.95)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache = args.out / 'features.npz'
    if cache.exists():
        saved = json.loads(str(np.load(cache)['meta']))
        want = meta(args, saved['taps'] if args.taps is None else args.taps)
        diff = {k: (saved.get(k), v) for k, v in want.items() if saved.get(k) != v}
        if diff:
            raise SystemExit(f'{cache} was extracted with other settings {diff}; use another --out or delete it')
    else:
        names, rows = read_rows(args.train_csv)
        extract(args, names, sample_rows(rows, args.per_domain, args.seed), device)
        full = np.asarray([r[1:] for r in rows], dtype=np.float32)
        dom = np.asarray([DOMAINS.index(r[0].split('/')[0]) for r in rows])
        annotated = np.stack([full[dom == d].sum(0) > 0 for d in range(len(DOMAINS))])  # from the full train CSV
        with np.load(cache) as z:
            data = dict(z)
        np.savez(cache, annotated=annotated, **data)
    analyse(args, device)


if __name__ == '__main__':
    main()
