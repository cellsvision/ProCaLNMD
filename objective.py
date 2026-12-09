import torch
from torch.nn import functional as F


def segmentation_loss(output, target, focal_alpha):
    """Compute Tversky and focal loss on softmax probabilities, ignoring label 2."""
    output = output.float()
    valid = target != 2
    if not valid.any():
        return output.sum() * 0.0

    scores = output.log_softmax(dim=1).exp()
    focal = output.new_zeros(())
    errors = []
    for cls in range(2):
        truth = target == cls
        score = scores[:, cls] * valid
        tp = (score * truth).sum()
        fp = (score * ~truth).sum()
        fn = ((1 - score) * truth).sum()
        overlap = tp / (tp + 0.3 * fp + 0.7 * fn).clamp_min(1e-7)
        errors.append((1 - overlap) * truth.any())

        label = truth[valid].float()
        bce = F.binary_cross_entropy_with_logits(output[:, cls][valid], label, reduction="none")
        weight = focal_alpha * label + (1 - focal_alpha) * (1 - label)
        focal = focal + (weight * (1 - (-bce).exp()).square() * bce).mean()
    return 0.1 * torch.stack(errors).mean().pow(4 / 3) + 0.9 * focal


@torch.no_grad()
def batch_ious(output, target):
    prediction = output.argmax(dim=1)
    valid = target != 2
    ious = []
    for cls in range(2):
        pred = (prediction == cls) & valid
        truth = target == cls
        intersection = (pred & truth).sum().double()
        union = (pred | truth).sum().double()
        ious.append(((intersection + 1e-5) / (union + 1e-5)).item())
    return ious
