import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import sink_probe as sp  # noqa: E402
from clip_vit import CLIPVision  # noqa: E402


def tiny_clip():
    torch.manual_seed(0)
    return CLIPVision((32, 16), width=64, layers=4, patch=8, embed=32).eval()


def test_clip_walker_matches_forward_and_attention_is_normalised():
    v = tiny_clip()
    x = torch.randn(2, 3, 32, 16)
    out = sp.Walker(v, 'b16', [2, 4])(x)
    assert sorted(out) == [2, 4]
    x_in, tokens, attn = out[4]
    assert torch.allclose(tokens, v.tokens(x), atol=1e-5)
    assert torch.allclose(x_in, v.tokens(x, 3), atol=1e-5)  # block 4 reads the output of block 3
    assert attn.shape == (2, 1, 9, 9)  # 64 width / 64 per head = 1 head, 1 CLS + 8 patches
    assert torch.allclose(attn.sum(-1), torch.ones(2, 1, 9), atol=1e-5)


def test_pe_walker_keeps_rope_and_captures_attention():
    pytest.importorskip('timm')
    from train import TimmPEVision
    torch.manual_seed(0)
    v = TimmPEVision((32, 16)).eval()
    x = torch.randn(1, 3, 32, 16)
    with torch.no_grad():
        ref = v.tokens(x)
    walker = sp.Walker(v, 'pe', [12])
    _, tokens, attn = walker(x)[12]
    assert walker.prefix == 1
    pa = sp.pool_attention(v, walker.final)
    assert pa.shape[-1] == tokens.shape[1]
    assert torch.allclose(pa.sum(-1), torch.ones_like(pa.sum(-1)), atol=1e-4)
    assert torch.allclose(tokens, ref, atol=1e-4)
    assert attn.shape[-1] == attn.shape[-2] == tokens.shape[1]
    assert torch.allclose(attn.sum(-1), torch.ones_like(attn.sum(-1)), atol=1e-4)


def test_sink_mask_and_stats_find_a_planted_sink():
    torch.manual_seed(0)
    b, n, d = 3, 32, 16
    patches = torch.randn(b, n, d)
    patches[:, 5] *= 50  # one high-norm token per image
    tokens = torch.cat([torch.randn(b, 1, d), patches], 1)
    attn = torch.full((b, 2, n + 1, n + 1), 0.1 / n)
    attn[..., 1 + 5] = 0.9  # every query looks at the sink
    attn = attn / attn.sum(-1, keepdim=True)
    uniform = torch.zeros(b, n, dtype=torch.bool)
    uniform[:, 5] = True
    stats, feats = sp.layer_stats(tokens, tokens, attn, 1, 3.0, uniform)
    assert torch.allclose(stats['sink_frac'], torch.full((b,), 1 / n))
    assert (stats['cls_attn_on_sinks'] > 0.8).all()
    assert (stats['patch_attn_on_sinks'] > 0.8).all()
    assert torch.allclose(stats['sinks_on_uniform'], torch.ones(b))
    assert torch.allclose(feats['sink'], patches[:, 5])
    assert torch.allclose(feats['body'], torch.cat([patches[:, :5], patches[:, 6:]], 1).mean(1), atol=1e-5)
    # padding is excluded from body as well
    uniform[:, 0] = True
    _, feats = sp.layer_stats(tokens, tokens, attn, 1, 3.0, uniform)
    assert torch.allclose(feats['body'], torch.cat([patches[:, 1:5], patches[:, 6:]], 1).mean(1), atol=1e-5)


def test_attention_mask_comes_from_the_block_input():
    b, n, d = 1, 16, 8
    x_in = torch.randn(b, 1 + n, d)
    x_in[:, 1 + 3] *= 50  # sink in the input at patch 3
    x_out = torch.randn(b, 1 + n, d)
    x_out[:, 1 + 9] *= 50  # sink moved to patch 9 in the output
    attn = torch.full((b, 1, n + 1, n + 1), 0.01)
    attn[..., 1 + 3] = 1.0
    attn = attn / attn.sum(-1, keepdim=True)
    stats, _ = sp.layer_stats(x_in, x_out, attn, 1, 3.0, torch.zeros(b, n, dtype=torch.bool))
    assert stats['cls_attn_on_sinks'].item() > 0.8


def test_uniform_patches_flags_real_letterbox_padding():
    from clip_vit import CLIP_MEAN, CLIP_STD
    pad = torch.tensor([(round(m * 255) / 255 - m) / s for m, s in zip(CLIP_MEAN, CLIP_STD)])  # what Images pads with
    assert pad.abs().max() > 1e-3 and pad.std() > 1e-4  # a constant per channel, not 0
    x = torch.randn(1, 3, 16, 16)
    x[..., :8, :] = pad.view(3, 1, 1)  # top two 8x8 patches are padding
    u = sp.uniform_patches(x, 8, 4)
    assert u.tolist() == [[True, True, False, False]]


def test_probes_recover_planted_signals():
    rng = np.random.default_rng(0)
    n, d = 600, 8
    domains = np.repeat(np.arange(3), n // 3)
    x_dom = rng.normal(size=(n, d))
    x_dom[:, 0] += domains * 3.0  # dataset ID decodable
    assert sp.domain_probe(x_dom.astype(np.float16), domains) > 0.9
    assert sp.domain_probe(rng.normal(size=(n, d)).astype(np.float16), domains) < 0.5
    names = list(sp.FINE) + ['Gender-Female']
    labels = (rng.random((n, len(names))) < 0.5).astype(np.float32)
    x = rng.normal(size=(n, d)) * 0.1
    x[:, :len(names)] += labels * 2 - 1  # attributes linearly decodable in every domain
    labels[domains == 0, 0] = 0  # glasses never annotated in domain 0 -> masked, scored nowhere there
    annotated = np.stack([labels[domains == d].sum(0) > 0 for d in range(3)])
    assert not annotated[0, 0]
    scores = sp.lodo_scores(x.astype(np.float16), labels, domains, annotated)
    res = sp.summarise(scores, labels, domains, annotated, names)
    assert all(r['auc_fine'] > 0.95 and r['mA_fine'] > 0.9 for r in res.values())


def test_auc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y = (rng.random(200) < 0.3).astype(float)
    s = np.round(rng.normal(size=200) + y, 1)  # many ties
    assert abs(sp.auc(s, y) - roc_auc_score(y, s)) < 1e-9


def test_bootstrap_gain_is_null_on_identical_scores():
    rng = np.random.default_rng(2)
    y = (rng.random((300, 2)) < 0.4).astype(float)
    z = rng.normal(size=(300, 2)) + y
    mean, lo, hi = sp.bootstrap_gain(z, z.copy(), y, [0, 1], n=50)
    assert mean == lo == hi == 0.0


def test_signals_logic():
    class A:
        max_sink_frac, min_attn_share, min_domain_gap, ceiling = 0.05, 0.25, 0.05, 0.95

    def layer(frac, share, dom):
        return {'sink_frac': frac, 'cls_attn_on_sinks': share, 'domain_acc': dom}

    rep = {'taps': [4, 6, 8], 'depth': 8, 'domain_acc_geometry': 0.7, 'layers': {
        4: layer(0.2, 0.1, {'sink': .6, 'body': .6, 'cls': .6}),
        6: layer(0.1, 0.1, {'sink': .6, 'body': .6, 'cls': .6}),
        8: layer(0.02, 0.6, {'sink': .9, 'body': .7, 'cls': .8})},
        'layer_gain': {4: {'Market1501': (.03, .01, .05), 'PA100k': (.02, .005, .04), 'PETA': (.0, -.01, .01)},
                       6: {'Market1501': (.01, -.01, .03), 'PA100k': None, 'PETA': (.0, -.01, .01)}}}
    s = sp.signals(rep, A)
    assert s['signal1_sinks']['status'] == 'pass'
    assert s['signal2_domain']['status'] == 'pass'
    assert s['signal3_layers'] == {'status': 'pass', 'winners': {4: ['Market1501', 'PA100k']}, 'compared': [4, 6]}
    assert s['go']
    rep['domain_acc_geometry'] = 0.99  # geometry alone identifies the dataset -> token decodability says nothing
    assert sp.signals(rep, A)['signal2_domain']['status'] == 'undetermined'
    rep['layer_gain'][4]['PA100k'] = (.01, -.002, .03)
    assert sp.signals(rep, A)['signal3_layers']['status'] == 'fail'


def test_default_taps_include_preregistered_layers():
    assert {12, 18, 24} <= set(sp.default_taps(24))
    assert {6, 9, 12} <= set(sp.default_taps(12))
