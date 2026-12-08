import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from train import PARPlus, TapQueryHead  # noqa: E402

SIZE = (64, 32)


def test_head_is_zero_at_init_and_masks_sinks():
    torch.manual_seed(0)
    head = TapQueryHead(width=32, n_taps=2, sink_k=3.0, heads=4).eval()
    taps = [torch.randn(2, 16, 32), torch.randn(2, 16, 32)]
    assert torch.equal(head(taps), torch.zeros(2, 40))
    torch.nn.init.normal_(head.out_w)
    taps[1][:, 4] *= 60  # a high-norm sink token in the second block
    ref = head(taps)
    assert 0 < head.sink_frac < 0.1
    moved = [taps[0], taps[1].clone()]
    moved[1][:, 4] = torch.randn(2, 32) * 60  # another direction, still a sink (LayerNorm ignores pure rescaling)
    assert torch.allclose(head(moved), ref, atol=1e-5)
    head.sink_k = 0.0  # mask off: the same change now matters
    assert not torch.allclose(head(moved), head(taps), atol=1e-4)


def test_head_never_masks_every_key(monkeypatch):
    head = TapQueryHead(width=8, n_taps=1, sink_k=3.0, heads=2).eval()
    monkeypatch.setattr(TapQueryHead, 'sinks', staticmethod(lambda t, k: torch.ones(t.shape[:2], dtype=torch.bool)))
    torch.nn.init.normal_(head.out_w)
    out = head([torch.randn(3, 5, 8)])
    assert torch.isfinite(out).all()
    assert head.sink_frac == 0.0


@pytest.mark.parametrize('arch', ['b16', 'pe'])
def test_tap_query_starts_as_the_linear_model_and_keeps_rope(arch):
    torch.manual_seed(0)
    model = PARPlus(SIZE, 'linear', arch=arch).eval()
    x = torch.randn(2, 3, *SIZE)
    with torch.no_grad():
        base = model(x)
        model.set_tap_query([6, 9, 0], sink_k=3.0)
        model.eval()
        assert model.tap_layers == (6, 9, 12)
        assert model.tap_prefix == 1
        final, taps = model.walk(x)
        assert len(taps) == 3 and torch.allclose(taps[-1], final)
        assert torch.allclose(final, model.vision.tokens(x), atol=1e-4)  # PE: RoPE passed to every block
        assert torch.allclose(model(x), base, atol=1e-5)  # zero-init head


def test_grad_checkpointing_reaches_head_and_tuned_blocks():
    torch.manual_seed(0)
    model = PARPlus(SIZE, 'linear', arch='pe')
    model.set_tap_query([6, 0], sink_k=3.0)
    torch.nn.init.normal_(model.tap_query.out_w, std=0.01)
    model.vision.grad_ckpt = True
    model.train()
    model(torch.randn(2, 3, *SIZE)).sum().backward()
    assert model.tap_query.queries.grad is not None and model.tap_query.queries.grad.abs().sum() > 0
    assert model.vision.layers[5].attn.qkv.weight.grad is not None  # block 6 gets gradient through its tap


def test_query_head_uses_backbone_width():
    model = PARPlus(SIZE, 'linear', extra='query', arch='pel')
    assert model.extra.queries.shape[1] == 1024
