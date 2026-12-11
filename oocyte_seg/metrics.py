"""Losses, segmentation metrics and morphometry."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft multi-class Dice loss; complements cross-entropy on the thin zona class."""
    probs = logits.softmax(1)
    onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    inter = (probs * onehot).sum((0, 2, 3))
    denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (denom + eps)).mean()


def per_class_scores(pred: np.ndarray, target: np.ndarray, num_classes: int) -> dict[str, list[float]]:
    dice, iou = [], []
    for c in range(num_classes):
        p, t = pred == c, target == c
        inter, union = (p & t).sum(), (p | t).sum()
        dice.append(float(2 * inter / (p.sum() + t.sum())) if (p.sum() + t.sum()) else 1.0)
        iou.append(float(inter / union) if union else 1.0)
    return {"dice": dice, "iou": iou}


def morphometry(mask: np.ndarray, um_per_px: float = 1.0) -> dict[str, float]:
    """Clinically used measurements from a predicted mask.

    Ooplasm diameter is the equivalent-circle diameter of the ooplasm region.
    Zona thickness is the difference between the equivalent radii of
    (zona + ooplasm) and ooplasm. Both are in microns given the scale.
    """
    oo = (mask == 2).sum()
    whole = ((mask == 1) | (mask == 2)).sum()
    r_oo, r_whole = np.sqrt(oo / np.pi), np.sqrt(whole / np.pi)
    return {"ooplasm_diameter": float(2 * r_oo * um_per_px), "zona_thickness": float((r_whole - r_oo) * um_per_px)}
