"""PAR adaptations of DB (COCO config) and TwoWayLoss. See baselines.lock."""
import torch
import torch.nn.functional as F


def db_focal(z, y, valid, counts):
    pos, total = counts
    freq = pos.clamp_min(1)
    repeat = (valid * y / freq).sum(1, keepdim=True)
    ratio = freq.reciprocal() / repeat.clamp_min(1e-12)
    rebalance = .1 + torch.sigmoid(10 * (ratio - .2))
    bias = .025 * (freq / (total - pos).clamp_min(1)).log()
    scale = 2 - y
    ce = F.binary_cross_entropy_with_logits((z.float() + bias) * scale, y.float(), reduction='none')
    return 2 * rebalance / scale * (-torch.expm1(-ce)).square() * ce


def two_way(z, y, valid):
    z = z.float()
    pos = valid.bool() & (y > 0)
    neg = valid.bool() & (y == 0)
    result = 0
    for dim in (0, 1):
        use = pos.any(dim)
        p = (-z / 4).masked_fill(~pos, -1e8).logsumexp(dim) * 4
        n = z.masked_fill(~neg, -1e8).logsumexp(dim)
        result = result + (F.softplus(p + n) * use).sum() / use.sum().clamp_min(1)
    return result
