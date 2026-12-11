import numpy as np
from class_accounting import annotated_counts, annotated_pos_weight


def test_unannotated_images_do_not_inflate_negative_counts():
    labels = np.array([[1, 1], [0, 0], [0, 1], [0, 0]])
    domains = np.array([0, 0, 1, 1])
    availability = np.array([[1, 1], [0, 1]])
    pos, neg = annotated_counts(labels, domains, availability)
    np.testing.assert_array_equal(pos, [1, 2])
    np.testing.assert_array_equal(neg, [1, 2])
    np.testing.assert_array_equal(annotated_pos_weight(labels, domains, availability), [1, 1])
    duplicated = np.concatenate([labels, labels[2:]])
    np.testing.assert_equal(annotated_pos_weight(duplicated, [0, 0, 1, 1, 1, 1], availability)[0], 1)


def test_fully_annotated_counts_match_original_weight():
    labels = np.array([[1, 0], [0, 1], [0, 0]])
    np.testing.assert_allclose(annotated_pos_weight(labels, [0, 0, 0], [[1, 1]]), np.sqrt([2, 2]))


def test_cap_bounds_scalar_negative_optimum():
    import torch
    w = torch.tensor([1., 19., 42., 68.], dtype=torch.float64)
    c = 0.38
    t = torch.minimum(torch.full_like(w, 0.05), c / (w * (1 - c) + c))
    optimum = w * t / (w * t + 1 - t)
    assert torch.all(optimum <= c + 1e-12)
    z = torch.logit(optimum).requires_grad_()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z, t, pos_weight=w, reduction='sum')
    gradient, = torch.autograd.grad(loss, z)
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)
