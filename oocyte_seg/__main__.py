"""Train and evaluate: ``python -m oocyte_seg [--epochs N] [--data DIR]``."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from .data import CLASS_NAMES, NUM_CLASSES, FolderDataset, SyntheticOocytes, render_oocyte
from .metrics import dice_loss, morphometry, per_class_scores
from .unet import UNet


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def augment(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Random flips and 90-degree rotations, applied identically to image and mask."""
    if torch.rand(()) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    k = int(torch.randint(0, 4, ()))
    x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    # Brightness / contrast jitter on the image only.
    x = (x - 0.5) * (0.8 + 0.4 * torch.rand(x.shape[0], 1, 1, 1, device=x.device)) + 0.5
    return x, y


@torch.no_grad()
def predict(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    model.eval()
    return model(x).argmax(1)


def evaluate(model, loader, device) -> dict:
    scores = {"dice": [], "iou": []}
    for x, y in loader:
        pred = predict(model, x.to(device)).cpu().numpy()
        for p, t in zip(pred, y.numpy()):
            s = per_class_scores(p, t, NUM_CLASSES)
            scores["dice"].append(s["dice"])
            scores["iou"].append(s["iou"])
    dice, iou = np.array(scores["dice"]), np.array(scores["iou"])
    return {name: {"dice": round(float(dice[:, i].mean()), 4), "iou": round(float(iou[:, i].mean()), 4)}
            for i, name in enumerate(CLASS_NAMES)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="folder with images/ and masks/ (default: synthetic)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    torch.manual_seed(0)
    device = pick_device()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    if args.data:
        full = FolderDataset(args.data)
        n_test = max(1, len(full) // 5)
        train_ds, test_ds = random_split(full, [len(full) - n_test, n_test], torch.Generator().manual_seed(0))
    else:  # disjoint seeds: the test images are never seen in training
        train_ds, test_ds = SyntheticOocytes(args.n_train, seed=1), SyntheticOocytes(300, seed=2)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True)
    test_dl = DataLoader(test_ds, 32)

    model = UNet(num_classes=NUM_CLASSES).to(device)
    print(f"device={device}  params={sum(p.numel() for p in model.parameters()):,}  train={len(train_ds)}  test={len(test_ds)}")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=args.epochs * len(train_dl))

    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = augment(x.to(device), y.to(device))
            logits = model(x)
            loss = F.cross_entropy(logits, y) + dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(x)
        val = evaluate(model, test_dl, device) if epoch % 4 == 0 or epoch == args.epochs else None
        history.append({"epoch": epoch, "loss": total / len(train_ds), **({"test": val} if val else {})})
        msg = f"epoch {epoch:2d}  loss {total / len(train_ds):.4f}"
        if val:
            msg += "  dice " + " ".join(f"{k}={v['dice']:.3f}" for k, v in val.items())
        print(msg, flush=True)
    print(f"trained in {time.time() - t0:.0f}s")
    torch.save(model.state_dict(), out / "unet.pt")

    results = {"test": history[-1]["test"], "history": history}

    # Morphometry accuracy against the generator's ground-truth geometry (synthetic only).
    if not args.data:
        errs = {"ooplasm_diameter": [], "zona_thickness": []}
        for i in range(200):
            img, mask, meta = render_oocyte(128, np.random.default_rng(10_000 + i))
            pred = predict(model, torch.from_numpy(img)[None, None].to(device))[0].cpu().numpy()
            m_pred, m_true = morphometry(pred), morphometry(mask)
            for k in errs:
                errs[k].append(abs(m_pred[k] - m_true[k]))
        results["morphometry_mae_px"] = {k: round(float(np.mean(v)), 3) for k, v in errs.items()}
        print("morphometry MAE (px):", results["morphometry_mae_px"])

    # Qualitative figure.
    xs, ys = zip(*[test_ds[i] for i in range(4)])
    x = torch.stack(xs).to(device)
    preds = predict(model, x).cpu().numpy()
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.6))
    for j in range(4):
        axes[0, j].imshow(xs[j][0], cmap="gray")
        axes[1, j].imshow(ys[j], cmap="viridis", vmin=0, vmax=2)
        axes[2, j].imshow(preds[j], cmap="viridis", vmin=0, vmax=2)
        m = morphometry(preds[j])
        axes[2, j].set_xlabel(f"diam {m['ooplasm_diameter']:.0f}px  zona {m['zona_thickness']:.1f}px", fontsize=8)
    for ax, title in zip(axes[:, 0], ["image", "ground truth", "prediction"]):
        ax.set_ylabel(title)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("U-Net oocyte segmentation (purple: medium, teal: zona pellucida, yellow: ooplasm)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "predictions.png", dpi=120)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {out}/predictions.png, {out}/metrics.json, {out}/unet.pt")


if __name__ == "__main__":
    main()
