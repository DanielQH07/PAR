"""K9: threshold calculus of the weighted BCE losses in train.py."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import tct  # noqa: E402

CONFIGS = [  # (w, eps, mode, cap, smooth_positives_only)
    (1.0, 0.0, 'target', 0.0, False), (4.0, 0.0, 'target', 0.0, False), (4.0, 0.1, 'target', 0.0, False),
    (4.0, 0.1, 'hard', 0.0, False), (12.0, 0.1, 'target', 0.0, False), (12.0, 0.1, 'hard', 0.0, False),
    (30.0, 0.1, 'target', 0.0, False), (30.0, 0.1, 'hard', 0.0, False), (30.0, 0.1, 'target', 0.38, False),
    (8.0, 0.1, 'target', 0.38, False), (8.0, 0.1, 'target', 0.0, True), (8.0, 0.1, 'hard', 0.0, True),
    (0.3, 0.2, 'hard', 0.0, False),
]


def torch_loss(z, y, w, eps, mode, cap, spo):
    """Mirror of the loss block in src/train.py (target/hard, CAPS, smooth-positives-only)."""
    w_t = torch.full((z.shape[-1],), float(w), dtype=torch.float64)
    target = y * (1 - eps / 2) if spo else y * (1 - eps) + eps / 2
    if cap:
        old_t = 0.0 if spo else eps / 2
        pstar = w_t * old_t / (w_t * old_t + 1 - old_t)
        neg_t = torch.where(pstar > cap, cap / (w_t * (1 - cap) + cap), torch.full_like(pstar, old_t))
        target = torch.where(y > 0.5, target, neg_t.expand_as(y))
    if mode == 'hard':
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, target, reduction='none')
        return loss * torch.where(y > 0.5, w_t, 1.0)
    return torch.nn.functional.binary_cross_entropy_with_logits(z, target, pos_weight=w_t, reduction='none')


@pytest.mark.parametrize('cfg', CONFIGS)
def test_coefficients_describe_loss(cfg):
    w, eps, mode, cap, spo = cfg
    A1, B1, A0, B0 = (float(np.squeeze(c)) for c in tct.coefficients(np.array([w]), eps, mode, cap, spo))
    z = torch.linspace(-6, 6, 101, dtype=torch.float64)[:, None]
    p = torch.sigmoid(z)
    for yv, (A, B) in ((1.0, (A1, B1)), (0.0, (A0, B0))):
        got = torch_loss(z, torch.full_like(z, yv), w, eps, mode, cap, spo)
        want = -A * torch.log(p) - B * torch.log(1 - p)
        assert torch.allclose(got, want, atol=1e-6)


@pytest.mark.parametrize('cfg', CONFIGS)
def test_pstar_is_numeric_minimiser(cfg):
    w, eps, mode, cap, spo = cfg
    co = [float(np.squeeze(c)) for c in tct.coefficients(np.array([w]), eps, mode, cap, spo)]
    grid = np.linspace(1e-5, 1 - 1e-5, 200001)
    for eta in (0.02, 0.1, 0.3, 0.5, 0.8):
        a = eta * co[0] + (1 - eta) * co[2]
        b = eta * co[1] + (1 - eta) * co[3]
        risk = -a * np.log(grid) - b * np.log(1 - grid)
        assert abs(grid[risk.argmin()] - tct.p_star(eta, *co)) < 1e-3


@pytest.mark.parametrize('cfg', CONFIGS)
def test_tau_eff_bisection(cfg):
    w, eps, mode, cap, spo = cfg
    co = [float(np.squeeze(c)) for c in tct.coefficients(np.array([w]), eps, mode, cap, spo)]
    formula = tct.tau_eff(*co)
    f = lambda eta: tct.p_star(eta, *co) - 0.5
    if f(0.0) > 0:  # degenerate: predicts positive for every eta
        assert formula <= 0
        return
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    assert abs(lo - formula) < 1e-3


def test_table_of_plan():
    w, eps = 4.0, 0.1
    assert tct.tau_eff_for(np.array(1.0), 0.0) == pytest.approx(0.5)
    assert tct.tau_eff_for(np.array(w), 0.0, 'hard') == pytest.approx(1 / (1 + w))
    assert tct.tau_eff_for(np.array(w), eps, 'hard') == pytest.approx(1 / (1 + w))       # LS does not move it
    assert tct.tau_eff_for(np.array(w), eps, 'target') == pytest.approx((1 / (1 + w) - eps / 2) / (1 - eps))
    assert tct.tau_eff_for(np.array(19.0), 0.1, 'target') == pytest.approx(0.0, abs=1e-12)  # w = 2/eps - 1
    assert tct.tau_eff_for(np.array(25.0), 0.1, 'target') < 0


def test_tct_weight_hits_target():
    pi = np.array([0.005, 0.02, 0.1, 0.4, 0.7])
    for kappa in (0, 0.25, 0.5, 1):
        tau = tct.tct_tau(pi, kappa)
        assert np.allclose(tct.tau_eff_for(tct.tct_weight(tau), 0.1, 'hard'), tau)
    assert np.allclose(tct.tct_tau(pi, 0), 0.5) and np.allclose(tct.tct_tau(pi, 1), pi)


def test_scope_annotated_toy():
    # domain 0 annotates attr 1, domain 1 does not (all its labels for attr 1 are 0 = missing)
    labels = np.array([[1, 1], [0, 0], [0, 1], [1, 0], [0, 0], [0, 0]], dtype=np.float32)
    domains = np.array([0, 0, 0, 1, 1, 1])
    annotated = np.array([[1, 1], [1, 0]], dtype=np.float32)
    pos, tot = tct.scope_counts(labels, domains, annotated, 'all')
    assert pos.tolist() == [2, 2] and tot.tolist() == [6, 6]
    pos, tot = tct.scope_counts(labels, domains, annotated, 'annotated')
    assert pos.tolist() == [2, 2] and tot.tolist() == [6, 3]      # attr 1: only domain 0 counted
    sw = np.array([1, 1, 1, 2, 2, 2.0])
    pos, tot = tct.scope_counts(labels, domains, annotated, 'effective', sw)
    assert pos.tolist() == [3, 2] and tot.tolist() == [9, 3]
    # annotated scope reproduces class_accounting.annotated_pos_weight (old --pw-annotated)
    from class_accounting import annotated_pos_weight
    pos, tot = tct.scope_counts(labels, domains, annotated, 'annotated')
    assert np.allclose(tct.legacy_pos_weight(pos, tot, 0.5, 'annotated'),
                       annotated_pos_weight(labels, domains, annotated, 0.5))


# ---- E1/E4: negative-image weight (TCT-sym, Jia weights) -------------------------------------------
def torch_loss_neg(z, y, w, nw, eps):
    """Mirror of the hard-mode loss in src/train.py with a negative weight (TCT-sym / --weight-mode jia)."""
    target = y * (1 - eps) + eps / 2
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z, target, reduction='none')
    return loss * torch.where(y > 0.5, torch.tensor(float(w), dtype=torch.float64),
                              torch.tensor(float(nw), dtype=torch.float64))


@pytest.mark.parametrize('w,nw,eps', [(3.0, 1 / 3.0, 0.1), (9.0, 1 / 9.0, 0.0), (2.0, 0.7, 0.1), (np.e, 1.0, 0.2)])
def test_neg_weight_coefficients_and_minimiser(w, nw, eps):
    co = [float(np.squeeze(c)) for c in tct.coefficients(np.array([w]), eps, 'hard', neg_w=nw)]
    z = torch.linspace(-6, 6, 101, dtype=torch.float64)[:, None]
    p = torch.sigmoid(z)
    for yv, (A, B) in ((1.0, co[:2]), (0.0, co[2:])):
        got = torch_loss_neg(z, torch.full_like(z, yv), w, nw, eps)
        assert torch.allclose(got, -A * torch.log(p) - B * torch.log(1 - p), atol=1e-6)
    # with symmetric smoothing the threshold is nw / (w + nw), whatever eps
    assert abs(tct.tau_eff(*co) - nw / (w + nw)) < 1e-9


def test_neg_weight_default_is_legacy():
    w = np.array([0.5, 3.0, 40.0])
    for a, b in zip(tct.coefficients(w, 0.1, 'hard'), tct.coefficients(w, 0.1, 'hard', neg_w=1.0)):
        assert np.array_equal(a, b)


@pytest.mark.parametrize('tau', [0.01, 0.05, 0.2, 0.45])
def test_tct_split_same_threshold(tau):
    for split in ('pos', 'sym'):
        wp, wn = tct.tct_split(np.array([tau]), split)
        assert abs(float(tct.tau_eff_for(wp, 0.1, 'hard', neg_w=wn)[0]) - tau) < 1e-9
    wp_sym, _ = tct.tct_split(np.array([tau]), 'sym')
    wp_pos, _ = tct.tct_split(np.array([tau]), 'pos')
    assert np.allclose(wp_sym ** 2, wp_pos)  # sym = square root of the positive-only weight


def test_jia_weights_threshold_floor():
    r = np.array([0.001, 0.014, 0.16, 0.45, 0.9])
    wp, wn = tct.jia_weights(r)
    tau = tct.tau_eff_for(wp, 0.1, 'hard', neg_w=wn)
    assert np.allclose(tau, 1 / (1 + np.exp(1 - 2 * r)))
    assert tau.min() >= 1 / (1 + np.e) - 1e-12  # never reaches prior-level thresholds for rare attributes


def test_caps_controls_keep_tau_and_mass():
    total = 60000.0
    pos = total * np.array([0.0003, 0.001, 0.01, 0.05, 0.2, 0.5, 0.9])
    w, caps, tau = tct.caps_reference(pos, total)
    w16, t_neg = tct.matched_neg_target(w, tau)  # C16
    assert ((t_neg >= 0) & (t_neg < 0.5)).all()
    assert np.abs(tct.tau_eff(w16 * 0.95, w16 * 0.05, t_neg, 1 - t_neg) - tau).max() < 1e-9
    assert np.array_equal(w16[:-1], w[:-1]) and t_neg[-1] == 0 and (t_neg[:-1] > 0).all()
    hard = tct.coefficients(tct.tct_weight(tau), 0.1, 'hard')  # C17
    prior = pos / total
    scale = tct.loss_mass(prior, *caps) / tct.loss_mass(prior, *hard)
    scaled = [scale * c for c in hard]
    assert np.allclose(tct.loss_mass(prior, *scaled), tct.loss_mass(prior, *caps))
    assert np.allclose(tct.tau_eff(*scaled), tau)
