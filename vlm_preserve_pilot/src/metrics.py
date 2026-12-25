import numpy as np
from sklearn.metrics import average_precision_score
from scipy.special import logit


def decisions(y, z, t=0):
    ok = y.sum(0) > 0
    p = z[:, ok] > t
    g = y[:, ok].astype(bool)
    ma = (
        0.5
        * ((p & g).sum(0) / g.sum(0) + (~p & ~g).sum(0) / (~g).sum(0).clip(1)).mean()
    )
    hit = (p & g).sum(1)
    prec = (hit / p.sum(1).clip(1)).mean()
    rec = (hit / g.sum(1).clip(1)).mean()
    f = 2 * prec * rec / max(prec + rec, 1e-20)
    return dict(mA=100 * ma, F1=100 * f, H=200 * ma * f / max(ma + f, 1e-20))


def tune(y, z):
    grid = logit(np.arange(1, 20) / 20)
    return max(grid, key=lambda t: (decisions(y, z, t)["H"], -abs(t)))


def ap(y, z):
    valid = y.min(0) != y.max(0)
    out = np.full(y.shape[1], np.nan)
    out[valid] = 100 * average_precision_score(y[:, valid], z[:, valid], average=None)
    return out


def bands(y, z):
    s = np.sort(-z)
    a, b = [
        np.searchsorted(s, -z[y.astype(bool)], side=k) / len(y)
        for k in ["left", "right"]
    ]

    def integral(l, h):
        u, v = np.maximum(l, a), np.minimum(h, b)
        area = np.maximum(0, np.log(h / np.maximum(l, b)))
        i = v > u
        area[i] += (v[i] - u[i] - a[i] * np.log(v[i] / u[i])) / (b[i] - a[i])
        return 100 * area.mean() / np.log(h / l)

    return [integral(l, 10 * l) for l in [0.001, 0.01, 0.1]]


def paired_draws(groups, seed):
    _, inv = np.unique(groups, return_inverse=True)
    n = inv.max() + 1
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=500)
    return np.vstack([np.ones(n), counts]).astype(np.int16)[:, inv]


def boot_ap(z, y, weights):
    idx = np.argsort(-z, kind="stable")
    # Precision at the end of each tied score block containing positives.
    pos = np.flatnonzero(y[idx])
    ends, blocks = np.unique(
        np.searchsorted(-z[idx], -z[idx[pos]], side="right") - 1, return_index=True
    )
    out = []
    for w in np.array_split(weights, 10):
        mass = w[:, idx].cumsum(1, dtype=np.int32)[:, ends]
        inc = np.add.reduceat(w[:, idx[pos]], blocks, axis=1)
        hits = inc.cumsum(1)
        out.append(100 * ((hits / mass.clip(1)) * inc).sum(1) / hits[:, -1].clip(1))
    return np.concatenate(out)
