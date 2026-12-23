"""Source-only checkpoint selection on a shared optimization trajectory."""
import numpy as np
from sklearn.metrics import average_precision_score


def source_map(labels, logits, domains):
    scores = {}
    for domain in np.unique(domains):
        mask = domains == domain
        truth = labels[mask]
        valid = (truth.max(0) > truth.min(0))
        if not valid.any():
            raise ValueError(f'No eligible class on {domain}')
        scores[str(domain)] = float(average_precision_score(
            truth[:, valid], logits[mask][:, valid], average='macro'))
    return float(np.mean(list(scores.values()))), scores
