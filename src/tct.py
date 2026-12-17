"""Threshold calculus for weighted BCE + Threshold-Consistent Targets (TCT).

Every weighted BCE in train.py has the per-attribute form
    l(p; y) = -A_y log p - B_y log(1 - p),   y in {0, 1}
and predicts positive at p = 0.5 iff eta = P(y=1|x) > tau_eff with
    tau_eff = (B0 - A0) / ((A1 - B1) + (B0 - A0)).
"""
import numpy as np

SCOPES = ('all', 'annotated', 'effective')


def scope_counts(labels, domains, annotated, scope, sample_weight=None):
    """(positive, total) per attribute under a counting scope.
    all: every training image (legacy); annotated: only images whose domain annotates the attribute;
    effective: annotated and weighted by the sampler weight (old --pw-effective)."""
    labels = np.asarray(labels, dtype=np.float64)
    if scope == 'all':
        return labels.sum(0), np.full(labels.shape[1], float(len(labels)))
    mask = np.asarray(annotated, dtype=np.float64)[np.asarray(domains)]
    if scope == 'effective':
        mask = mask * np.asarray(sample_weight, dtype=np.float64)[:, None]
    elif scope != 'annotated':
        raise ValueError(scope)
    return (mask * labels).sum(0), mask.sum(0)


def legacy_pos_weight(pos, total, power, scope):
    """Exactly the formulas train.py used before TCT (kept bit-compatible)."""
    if scope == 'effective':
        return ((total - pos) / np.maximum(pos, 1e-8 + total * 1e-6)) ** power
    return ((total - pos) / np.maximum(pos, 1)) ** power


def tct_tau(prior, kappa, target='mA', f1=None):
    """Target threshold per attribute: pi^kappa * 0.5^(1-kappa) (mA) or F*/2 (F1)."""
    prior = np.clip(np.asarray(prior, dtype=np.float64), 1e-6, 1 - 1e-6)
    if target == 'F1':
        return np.clip(np.asarray(f1, dtype=np.float64) / 2, 1e-6, 0.5)
    return prior ** kappa * 0.5 ** (1 - kappa)


def tct_weight(tau):
    """Hard-label weight giving tau_eff = tau (label smoothing does not move it in hard mode)."""
    tau = np.asarray(tau, dtype=np.float64)
    return (1 - tau) / tau


def targets(eps, smooth_positives_only=False):
    """(t+, t-) soft targets from label smoothing eps."""
    return (1 - eps / 2, 0.0) if smooth_positives_only else (1 - eps / 2, eps / 2)


def caps_neg_target(w, t_neg, cap):
    """--neg-pstar-cap (target mode): negative target lowered so that w t/(w t + 1 - t) <= cap."""
    w = np.asarray(w, dtype=np.float64)
    pstar = w * t_neg / (w * t_neg + 1 - t_neg)
    return np.where(pstar > cap, cap / (w * (1 - cap) + cap), t_neg)


def coefficients(w, eps, mode='target', cap=0.0, smooth_positives_only=False, neg_w=1.0):
    """(A1, B1, A0, B0) per attribute for the loss train.py builds.
    neg_w (hard mode only): weight on the whole BCE of negative images (1 = legacy)."""
    w = np.asarray(w, dtype=np.float64)
    tp, tn = targets(eps, smooth_positives_only)
    tn = caps_neg_target(w, tn, cap) if cap else np.full_like(w, tn)
    if mode == 'target':  # PyTorch pos_weight multiplies the log p term of every image
        return w * tp, np.full_like(w, 1 - tp), w * tn, 1 - tn
    if mode == 'hard':    # weight multiplies the whole BCE of positive (w) / negative (neg_w) images
        nw = np.broadcast_to(np.asarray(neg_w, dtype=np.float64), w.shape)
        return w * tp, w * (1 - tp), nw * tn, nw * (1 - tn)
    raise ValueError(mode)


def tau_eff(A1, B1, A0, B0):
    num = np.asarray(B0 - A0, dtype=np.float64)
    return num / ((A1 - B1) + num)


def p_star(eta, A1, B1, A0, B0):
    a = eta * A1 + (1 - eta) * A0
    b = eta * B1 + (1 - eta) * B0
    return a / (a + b)


def tau_eff_for(w, eps, mode='target', cap=0.0, smooth_positives_only=False, neg_w=1.0):
    return tau_eff(*coefficients(w, eps, mode, cap, smooth_positives_only, neg_w))


def tct_split(tau, split='pos'):
    """(w_pos, w_neg) with w_neg/(w_pos + w_neg) = tau (hard mode, symmetric smoothing).
    pos: (1-tau)/tau on positives only (K3); sym: sqrt of that on positives, its inverse on negatives
    (same tau_eff, the largest weight shrinks from (1-tau)/tau to its square root)."""
    r = (1 - np.asarray(tau, dtype=np.float64)) / np.asarray(tau, dtype=np.float64)
    if split == 'pos':
        return r, np.ones_like(r)
    if split == 'sym':
        return np.sqrt(r), 1 / np.sqrt(r)
    raise ValueError(split)


def jia_weights(prior):
    """Weighted BCE of Li et al. 2015 / Jia et al. 2020 (the standard PAR baseline):
    positives e^(1-r), negatives e^r, r = positive ratio. tau_eff = 1/(1+e^(1-2r)) >= 1/(1+e)."""
    r = np.asarray(prior, dtype=np.float64)
    return np.exp(1 - r), np.exp(r)


# ---- C16 / C17: controls for the residual gap between CAPS (C7) and hard-mode runs at the same tau_eff ----
def caps_reference(pos, total, eps=0.1, power=0.5, cap=0.38):
    """(w, (A1, B1, A0, B0), tau_eff) of the CAPS loss (C7): target mode, all-image counts, capped negative target."""
    w = legacy_pos_weight(np.asarray(pos, dtype=np.float64), total, power, 'all')
    coef = coefficients(w, eps, 'target', cap)
    return w, coef, tau_eff(*coef)


def matched_neg_target(w, tau, eps=0.1):
    """C16: (w, t-) giving tau_eff = tau in hard mode with positive weight w and t+ = 1 - eps/2.
    From tau = (1 - 2t-) / (w (1 - eps) + 1 - 2t-):  t- = (1 - (1 - eps) w tau / (1 - tau)) / 2.
    Very common attributes (prior ~0.9: Age-Adult, Trousers&Shorts) would need t- < 0; they get t- = 0 and the
    weight that keeps tau, w = (1 - tau) / ((1 - eps) tau)."""
    w, tau = np.asarray(w, dtype=np.float64), np.asarray(tau, dtype=np.float64)
    t = (1 - (1 - eps) * w * tau / (1 - tau)) / 2
    w = np.where(t < 0, (1 - tau) / ((1 - eps) * tau), w)
    t = np.maximum(t, 0.0)
    if (t > 1).any():
        raise ValueError(f'negative target above 1: {t.max()}')
    return w, t


def loss_mass(prior, A1, B1, A0, B0):
    """C17: expected total BCE coefficient per attribute, pi (A1 + B1) + (1 - pi)(A0 + B0)."""
    return prior * (A1 + B1) + (1 - prior) * (A0 + B0)
