"""Training-only counts; availability must be supplied independently of this function."""
import numpy as np


def annotated_counts(labels, domains, availability):
    labels = np.asarray(labels, dtype=np.float64)
    mask = np.asarray(availability, dtype=bool)[np.asarray(domains)]
    if mask.shape != labels.shape or not np.isin(labels[mask], [0, 1]).all():
        raise ValueError('Expected binary labels for available image/attribute pairs')
    positive = np.where(mask, labels, 0).sum(axis=0)
    negative = np.where(mask, 1 - labels, 0).sum(axis=0)
    return positive, negative


def annotated_pos_weight(labels, domains, availability, power=0.5):
    positive, negative = annotated_counts(labels, domains, availability)
    return (negative / np.maximum(positive, 1)) ** power
