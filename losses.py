"""Loss terms for train_dev.py.

  weighted cross entropy   the loss of the reported runs (majority labels)
  soft cross entropy       the same loss with a label distribution as target
  Lovasz-softmax           a surrogate of the Jaccard (IoU) loss, Berman,
                           Triki and Blaschko (CVPR 2018), written from the
                           algorithm in the paper

Run  python losses.py  for the self-checks (CPU, a few seconds).
"""

import torch
import torch.nn.functional as F


def soft_cross_entropy(logits, target_distribution, class_weights):
    """logits [P, C]; target_distribution [P, C], rows sum to 1 or to 0.

    Rows that sum to 0 (cells without labelled points) are ignored. With
    one-hot rows this equals F.cross_entropy(..., weight=class_weights).
    """
    log_p = F.log_softmax(logits, dim=1)
    weighted = target_distribution * class_weights.unsqueeze(0)
    denominator = weighted.sum().clamp_min(1e-12)
    return -(weighted * log_p).sum() / denominator


def lovasz_gradient(sorted_foreground):
    """Gradient of the Lovasz extension of the Jaccard loss (Algorithm 1)."""
    total = sorted_foreground.sum()
    intersection = total - sorted_foreground.cumsum(dim=0)
    union = total + (1.0 - sorted_foreground).cumsum(dim=0)
    jaccard = 1.0 - intersection / union
    if jaccard.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax(probabilities, labels):
    """probabilities [P, C] (softmax), labels [P] in 0..C-1 (no ignore label).

    Average over the classes present in the batch.
    """
    losses = []
    for c in range(probabilities.shape[1]):
        foreground = (labels == c).to(probabilities.dtype)
        if foreground.sum() == 0:
            continue
        errors = (foreground - probabilities[:, c]).abs()
        errors_sorted, order = torch.sort(errors, descending=True)
        losses.append(torch.dot(errors_sorted, lovasz_gradient(foreground[order])))
    if not losses:
        return probabilities.sum() * 0.0
    return torch.stack(losses).mean()


def _self_check():
    torch.manual_seed(0)
    classes, points = 19, 5000
    labels = torch.randint(classes, (points,))
    logits = torch.randn(points, classes, dtype=torch.float64)
    weights = torch.rand(classes, dtype=torch.float64) + 0.1

    # 1. soft cross entropy with one-hot targets equals weighted cross entropy
    one_hot = F.one_hot(labels, classes).to(torch.float64)
    a = soft_cross_entropy(logits, one_hot, weights)
    b = F.cross_entropy(logits, labels, weight=weights)
    assert abs(float(a - b)) < 1e-10, (float(a), float(b))

    # 2. rows without mass are ignored
    one_hot[:100] = 0.0
    a = soft_cross_entropy(logits, one_hot, weights)
    b = F.cross_entropy(logits[100:], labels[100:], weight=weights)
    assert abs(float(a - b)) < 1e-10, (float(a), float(b))

    # 3. Lovasz-softmax of a hard prediction equals 1 - IoU, averaged over present classes
    predicted = torch.where(torch.rand(points) < 0.7, labels, torch.randint(classes, (points,)))
    hard = F.one_hot(predicted, classes).to(torch.float64)
    expected = []
    for c in range(classes):
        tp = ((predicted == c) & (labels == c)).sum().item()
        union = ((predicted == c) | (labels == c)).sum().item()
        if (labels == c).sum() > 0:
            expected.append(1.0 - tp / union)
    a = float(lovasz_softmax(hard, labels))
    b = sum(expected) / len(expected)
    assert abs(a - b) < 1e-10, (a, b)

    # 4. a perfect prediction has zero loss; the loss has a gradient
    assert float(lovasz_softmax(F.one_hot(labels, classes).to(torch.float64), labels)) < 1e-12
    free = logits.clone().requires_grad_(True)
    lovasz_softmax(free.softmax(dim=1), labels).backward()
    assert torch.isfinite(free.grad).all() and float(free.grad.abs().sum()) > 0
    print("losses.py self-checks passed")


if __name__ == "__main__":
    _self_check()
