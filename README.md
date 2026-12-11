# Oocyte segmentation and morphometry with U-Net

A PyTorch U-Net that segments oocyte microscopy images into **medium, zona pellucida and ooplasm**. It then turns the predicted mask into the measurements embryologists use for morphological assessment: **ooplasm diameter and zona pellucida thickness**.

> **Data note.** Annotated clinical oocyte images can't be shared publicly, so this repo includes a procedural generator of brightfield-like images built to reproduce real failure modes. Real data loads through `--data` with the same pipeline. This is an open reference implementation of the approach behind a production oocyte-grading module. It contains no clinical images or proprietary code.

![predictions](reports/predictions.png)

## Results (synthetic benchmark, 300 held-out images, 16 epochs, ~2 min on an Apple M-series GPU)

| Class | Dice | IoU |
|---|---|---|
| Medium (background) | 0.997 | 0.994 |
| **Zona pellucida** | **0.976** | **0.953** |
| Ooplasm | 0.996 | 0.993 |

Morphometry mean absolute error against ground-truth masks, over 200 unseen images: **0.11 px** ooplasm diameter, **0.17 px** zona thickness.

Training and test images come from disjoint random seeds. The zona pellucida is the hardest class: it's a thin ring (5–12 px), often low-contrast, and partly hidden by cumulus cells. That's why the loss combines cross-entropy with soft Dice.

## What makes the synthetic data hard

The generator in [oocyte_seg/data.py](oocyte_seg/data.py) builds in the challenges found in real embryology images:

- Irregular, slightly elliptical oocyte boundaries, often off-centre or cut off at the image edge
- Zona contrast that ranges from clear to nearly invisible
- **Residual cumulus cells occluding the zona.** The label under them stays *zona*, so the network has to learn a shape prior, not just intensity.
- Polar bodies in the perivitelline space, plus debris in the medium
- Uneven illumination, defocus blur and sensor noise

## Quick start

```bash
pip install -r requirements.txt
python -m oocyte_seg                    # synthetic: trains, evaluates, writes reports/
python -m oocyte_seg --data my_dataset  # real data: my_dataset/images/*.png + masks/*.png (ids 0,1,2)
pytest -q
```

The script picks CUDA, Apple MPS or CPU automatically.

## Method

| Component | Choice |
|---|---|
| Architecture | U-Net, 4 levels, 16 base channels, batch norm (1.9M parameters) |
| Loss | Cross-entropy + multi-class soft Dice |
| Optimiser | AdamW with a one-cycle learning-rate schedule |
| Augmentation | Flips, 90° rotations, brightness/contrast jitter (geometric transforms applied to image and mask together) |
| Metrics | Per-class Dice and IoU; morphometry MAE |
| Morphometry | Equivalent-circle diameter of the ooplasm; zona thickness = equivalent radius of (zona + ooplasm) − equivalent radius of ooplasm. Converted to µm with the microscope scale. |

## Tests

`pytest -q` runs 7 tests: U-Net shapes, generator validity and determinism, anatomical consistency (zona surrounds ooplasm), Dice metric and loss on perfect predictions, morphometry on an analytic disc with known size, image–mask alignment under augmentation, and a short overfit run to confirm the model learns.

## Extending to real data

- Fine-tune on annotated clinic images, starting from the synthetic-pretrained weights
- Add perivitelline space and polar body as extra classes for full morphological grading
- Report agreement with embryologist measurements (Bland–Altman) rather than Dice alone
