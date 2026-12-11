import numpy as np
import torch

from oocyte_seg.__main__ import augment
from oocyte_seg.data import NUM_CLASSES, SyntheticOocytes, render_oocyte
from oocyte_seg.metrics import dice_loss, morphometry, per_class_scores
from oocyte_seg.unet import UNet


def test_unet_output_shape_matches_input():
    out = UNet(num_classes=NUM_CLASSES, base=8)(torch.randn(2, 1, 128, 128))
    assert out.shape == (2, NUM_CLASSES, 128, 128)


def test_synthetic_sample_is_valid_and_deterministic():
    ds = SyntheticOocytes(4, seed=3)
    x, y = ds[1]
    assert x.shape == (1, 128, 128) and y.shape == (128, 128)
    assert 0 <= x.min() and x.max() <= 1
    assert set(torch.unique(y).tolist()) <= {0, 1, 2}
    assert torch.equal(ds[1][0], SyntheticOocytes(4, seed=3)[1][0])


def test_zona_surrounds_ooplasm():
    _, mask, _ = render_oocyte(128, np.random.default_rng(0))
    ys, xs = np.nonzero(mask == 2)
    cy, cx = int(ys.mean()), int(xs.mean())
    row = mask[cy]
    first_zona, first_oo = np.argmax(row == 1), np.argmax(row == 2)
    assert first_zona < first_oo  # moving inwards from the left, zona comes first


def test_dice_metric_and_loss_perfect_prediction():
    target = torch.from_numpy(render_oocyte(64, np.random.default_rng(1))[1])
    scores = per_class_scores(target.numpy(), target.numpy(), NUM_CLASSES)
    assert scores["dice"] == [1.0, 1.0, 1.0]
    logits = torch.nn.functional.one_hot(target, NUM_CLASSES).permute(2, 0, 1)[None].float() * 50
    assert dice_loss(logits, target[None]).item() < 1e-3


def test_morphometry_on_known_disc():
    yy, xx = np.mgrid[0:200, 0:200]
    rr = np.hypot(yy - 100, xx - 100)
    mask = np.zeros((200, 200), int)
    mask[rr < 50] = 1   # zona to radius 50
    mask[rr < 40] = 2   # ooplasm radius 40
    m = morphometry(mask, um_per_px=0.5)
    assert abs(m["ooplasm_diameter"] - 40) < 0.5   # 80 px * 0.5 um/px
    assert abs(m["zona_thickness"] - 5) < 0.3      # 10 px * 0.5 um/px


def test_augment_keeps_image_and_mask_aligned():
    x, y = SyntheticOocytes(2, seed=5)[0]
    torch.manual_seed(0)
    xa, ya = augment(x[None], y[None])
    # The darkest region (ooplasm) must still coincide with label 2 after augmentation.
    assert xa[0, 0][ya[0] == 2].mean() < xa[0, 0][ya[0] == 0].mean()


def test_tiny_training_run_reduces_loss():
    torch.manual_seed(0)
    model = UNet(num_classes=NUM_CLASSES, base=8, depth=3)
    x, y = map(torch.stack, zip(*[SyntheticOocytes(8, seed=9)[i] for i in range(8)]))
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    losses = []
    for _ in range(15):
        loss = torch.nn.functional.cross_entropy(model(x), y) + dice_loss(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.6 * losses[0]
