import numpy as np
import torch
import torch.nn.functional as F
from data import *
from metrics import ap
from tct import coefficients


def loss_fn(d, kind):
    w = d.w if kind == "C7" else np.ones_like(d.w)
    eps = 0.1 if kind in ("C7", "Smooth") else 0.0
    a, b, c, e = [
        torch.as_tensor(t, dtype=torch.float32, device="cuda")
        for t in coefficients(w, eps, cap=0.38)
    ]

    def loss(z, y, mask):
        return (
            (
                torch.where(y.bool(), a, c) * F.softplus(-z)
                + torch.where(y.bool(), b, e) * F.softplus(z)
            )
            * mask
        ).sum() / mask.sum()

    return loss


def refit(d, x, kind):
    torch.manual_seed(605)
    tr, val, test = [torch.as_tensor(a, device="cuda").float() for a in x]
    y, mask = [torch.tensor(a, device="cuda") for a in (d.y, d.mask)]
    net = torch.nn.Linear(tr.size(1), len(d.pi)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    loss = loss_fn(d, kind)
    best = -np.inf
    for epoch in range(1, 11):
        for i in torch.randperm(len(tr), device="cuda").split(1024):
            opt.zero_grad(set_to_none=True)
            loss(net(tr[i]), y[i], mask[i]).backward()
            opt.step()
        with torch.no_grad():
            zv = net(val).cpu().numpy()
            score = np.nanmean(ap(d.val, zv))
            if score > best:
                best = score
                result = (
                    zv,
                    net(test).cpu().numpy(),
                    epoch,
                    net.weight.detach().cpu().numpy().copy(),
                )
    return result


def gate(pi, beta):
    return np.minimum(1.0, (0.05 / pi.clip(1e-6)) ** beta)
