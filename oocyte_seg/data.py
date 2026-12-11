"""Datasets for oocyte segmentation.

Classes: 0 = background/medium, 1 = zona pellucida, 2 = ooplasm (cytoplasm).

``SyntheticOocytes`` renders brightfield-like images procedurally: an elliptical
ooplasm with granular texture, a concentric zona pellucida ring of variable
thickness, an optional polar body, debris, an uneven illumination field,
blur and sensor noise. The point is a reproducible benchmark for the
pipeline. ``FolderDataset`` loads real image/mask pairs with the same interface.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

NUM_CLASSES = 3
CLASS_NAMES = ["background", "zona_pellucida", "ooplasm"]


def render_oocyte(size: int = 128, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = rng or np.random.default_rng()
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # Off-centre, sometimes partly outside the field of view.
    cy, cx = size / 2 + rng.uniform(-0.22, 0.22, 2) * size
    r_ooplasm = rng.uniform(0.22, 0.30) * size
    zona = rng.uniform(0.04, 0.09) * size          # zona thickness in pixels
    ecc = rng.uniform(0.9, 1.1)                     # slight ellipticity
    theta = rng.uniform(0, np.pi)
    dy, dx = yy - cy, xx - cx
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = (-dx * np.sin(theta) + dy * np.cos(theta)) * ecc
    rr = np.sqrt(u**2 + v**2)
    # Irregular boundary: low-frequency radial perturbation.
    ang = np.arctan2(v, u)
    wobble = sum(rng.uniform(-1, 1) * np.sin(k * ang + rng.uniform(0, 6.28)) for k in (2, 3, 5)) * 0.6

    mask = np.zeros((size, size), np.int64)
    ooplasm = rr < r_ooplasm + wobble
    zona_ring = (rr < r_ooplasm + zona + wobble) & ~ooplasm
    mask[zona_ring] = 1
    mask[ooplasm] = 2

    medium = rng.uniform(0.55, 0.7)
    img = np.full((size, size), medium, np.float32)
    # Zona contrast varies from clear to barely visible against the medium.
    img[zona_ring] = medium + rng.uniform(0.03, 0.25)
    texture = gaussian_filter(rng.normal(0, 1, (size, size)), rng.uniform(0.8, 1.6))
    img[ooplasm] = rng.uniform(0.35, 0.5) + 0.06 * texture[ooplasm]
    # Perivitelline space: thin bright halo just inside the zona.
    pvs = (rr > r_ooplasm + wobble - 1.5) & ooplasm
    img[pvs] += 0.12
    # Polar body sitting in the perivitelline space (labelled as zona/background region, not ooplasm).
    if rng.random() < 0.6:
        a = rng.uniform(0, 2 * np.pi)
        py, px = cy + (r_ooplasm + zona * 0.5) * np.sin(a), cx + (r_ooplasm + zona * 0.5) * np.cos(a)
        pb = (yy - py) ** 2 + (xx - px) ** 2 < (zona * 0.45) ** 2
        img[pb] = rng.uniform(0.4, 0.5)
    # Debris in the medium.
    for _ in range(rng.integers(0, 6)):
        py, px = rng.uniform(0, size, 2)
        blob = (yy - py) ** 2 + (xx - px) ** 2 < rng.uniform(2, 5) ** 2
        img[blob & (mask == 0)] = rng.uniform(0.3, 0.8)
    # Residual cumulus cells clustered on the zona. They occlude it, but the
    # label under them stays zona, so the network has to learn a shape prior.
    if rng.random() < 0.5:
        a0 = rng.uniform(0, 2 * np.pi)
        for _ in range(rng.integers(4, 14)):
            a = a0 + rng.normal(0, 0.5)
            rad = r_ooplasm + zona * rng.uniform(0.3, 1.6)
            py, px = cy + rad * np.sin(a), cx + rad * np.cos(a)
            cell = (yy - py) ** 2 + (xx - px) ** 2 < rng.uniform(2.5, 4.5) ** 2
            img[cell & ~ooplasm] = rng.uniform(0.3, 0.85)
    # Acquisition artefacts.
    gy, gx = rng.uniform(-0.15, 0.15, 2)
    img += gy * (yy / size - 0.5) + gx * (xx / size - 0.5)
    img = gaussian_filter(img, rng.uniform(0.5, 2.2))          # focus variation
    img += rng.normal(0, rng.uniform(0.01, 0.08), img.shape)    # sensor noise
    meta = {"ooplasm_diameter_px": 2 * r_ooplasm, "zona_thickness_px": zona}
    return np.clip(img, 0, 1).astype(np.float32), mask, meta


class SyntheticOocytes(Dataset):
    def __init__(self, n: int, size: int = 128, seed: int = 0):
        self.n, self.size, self.seed = n, size, seed

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        img, mask, _ = render_oocyte(self.size, np.random.default_rng(self.seed * 1_000_003 + i))
        return torch.from_numpy(img)[None], torch.from_numpy(mask)


class FolderDataset(Dataset):
    """``root/images/*.png`` with matching ``root/masks/*.png`` holding class ids 0..2."""

    def __init__(self, root: str | Path, size: int = 128):
        self.images = sorted(Path(root, "images").glob("*.png"))
        self.root, self.size = Path(root), size
        if not self.images:
            raise FileNotFoundError(f"no images in {root}/images")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        path = self.images[i]
        img = Image.open(path).convert("L").resize((self.size, self.size), Image.BILINEAR)
        mask = Image.open(self.root / "masks" / path.name).resize((self.size, self.size), Image.NEAREST)
        return (torch.from_numpy(np.asarray(img, np.float32) / 255.0)[None],
                torch.from_numpy(np.asarray(mask, np.int64)))
