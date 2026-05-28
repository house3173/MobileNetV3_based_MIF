# MobileNetV3-MIF: MRI–PET Medical Image Fusion

A clean, research-friendly yet production-oriented PyTorch implementation of
the multi-stage hierarchical fusion network described in
[Medical_Image_Fusion_Pipeline_Pseudocode.md](Medical_Image_Fusion_Pipeline_Pseudocode.md).

The model uses:

1. **Encoder** — MobileNetV3-Small with **shared weights** across MRI and PET,
   producing a 4-scale feature pyramid (`H/2`, `H/4`, `H/8`, `H/16`).
2. **Hierarchical fusion**
   - Stage 0: `SimpleFusion` (concat + 1×1 conv).
   - Stage 1: `SEFusion` (squeeze-and-excitation channel attention).
   - Stage 2: `WindowCrossAttentionFusion` (bidirectional cross-attention in
     local windows).
   - Stage 3: `FullCrossAttentionFusion` (bidirectional global
     cross-attention).
3. **Decoder** — top-down reconstruction with **CARAFE upsampling**,
   decoder-side window cross-attention (Q from decoder, K/V from skip),
   adaptive gating, residual refinement, and a 2× CARAFE output head.

---

## 1. Project structure

```
.
├── configs/
│   └── default.yaml                 # All hyper-parameters & paths
├── data_MRI_PET/                    # Dataset (provided)
│   ├── train/{MRI,PET}/
│   └── test/{MRI,PET}/
├── scripts/
│   ├── train.py                     # Training entry point
│   ├── test.py                      # Test/evaluation entry point
│   └── infer.py                     # Single / folder inference
├── src/
│   ├── data/                        # Dataset & paired augmentations
│   │   ├── dataset.py
│   │   └── transforms.py
│   ├── models/                      # Network components
│   │   ├── encoder.py               # Shared MobileNetV3-Small encoder
│   │   ├── fusion.py                # SimpleFusion / SEFusion / WCA / FullCA
│   │   ├── attention.py             # window_partition / merge / MHA
│   │   ├── carafe.py                # CARAFE upsampling
│   │   ├── decoder.py               # CrossAttn + AdaptiveGate + Refine + Head
│   │   └── fusion_net.py            # Full pipeline assembly
│   ├── losses/                      # SSIM, gradient, perceptual, fusion loss
│   ├── metrics/                     # EN, MI, AG, SD, MLI, Qabf, SSIM, SCD, PSNR
│   ├── engine/                      # Trainer / Evaluator / optim factory
│   └── utils/                       # Config, logging, checkpoint, seeding, IO
├── metric/                          # Reference MATLAB / older Python metrics
├── requirements.txt
└── README.md
```

### Module responsibilities

| Module                              | Responsibility                                                                 |
| ----------------------------------- | ------------------------------------------------------------------------------ |
| `src/utils/config.py`               | YAML loading + dotted-key overrides (`--opts key.path=value`)                  |
| `src/utils/logger.py`               | File/stdout logging + TensorBoard wrapper                                      |
| `src/utils/seed.py`                 | Global RNG seeding for reproducibility                                         |
| `src/utils/checkpoint.py`           | Top-k checkpoint manager + `last.pt` / `best.pt`                               |
| `src/utils/image_io.py`             | Multi-format grayscale image read/write                                        |
| `src/data/dataset.py`               | `MRIPETDataset` (paired by filename) + train/val split + loader factory        |
| `src/data/transforms.py`            | Paired geometric & photometric augmentations                                   |
| `src/models/encoder.py`             | Shared MobileNetV3-Small feature extractor                                     |
| `src/models/attention.py`           | Window partition/merge and multi-head attention                                |
| `src/models/carafe.py`              | Content-aware upsampling                                                       |
| `src/models/fusion.py`              | The four fusion blocks                                                         |
| `src/models/decoder.py`             | Decoder stages + adaptive gate + output head                                   |
| `src/models/fusion_net.py`          | Wires the full forward pipeline                                                |
| `src/losses/*`                      | SSIM, gradient, perceptual losses + composite `FusionLoss`                     |
| `src/metrics/fusion_metrics.py`     | Reference NumPy implementations of common fusion metrics                       |
| `src/engine/trainer.py`             | Mixed-precision training, scheduler, early stopping, checkpoints, TensorBoard  |
| `src/engine/evaluator.py`           | Run model on a loader and report averaged metrics                              |
| `src/engine/optim.py`               | Optimizer / scheduler builders                                                 |

---

## 2. Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
```

`scipy` is required for `Qabf` (it is pulled in transitively by
`scikit-image`). If you cannot install it, `Qabf` falls back to a less
accurate numpy-only gradient.

---

## 3. Dataset preparation

Place paired MRI and PET grayscale images in the following layout (this is
already provided in `data_MRI_PET/`):

```
data_MRI_PET/
├── train/
│   ├── MRI/  <name>.png
│   └── PET/  <name>.png   # matching filenames
└── test/
    ├── MRI/  ...
    └── PET/  ...
```

Rules:

- Files in `MRI/` and `PET/` are paired by **filename**.
- Supported formats: `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`
  (configurable via `data.extensions`).
- Images do not have to be the same size as `data.image_size`; they are
  resized at load time.
- The train split is automatically partitioned into train / validation using
  `data.val_split`.

---

## 4. Training

```powershell
python scripts/train.py --config configs/default.yaml
```

Override any config key from the command line:

```powershell
python scripts/train.py --config configs/default.yaml `
    --opts train.epochs=300 optimizer.lr=2e-4 train.batch_size=4
```

What you get:

- `outputs/<exp>_<timestamp>/`
  - `config.yaml`                — the exact configuration used.
  - `train.log`                  — text log.
  - `tb/`                        — TensorBoard event files.
  - `checkpoints/`
    - `last.pt`                  — last epoch.
    - `best.pt`                  — best validation loss.
    - `epoch_XXXX.pt`            — top-k checkpoints.

Resume training:

```powershell
python scripts/train.py --opts train.resume=outputs/<exp>_<ts>/checkpoints/last.pt
```

Open TensorBoard:

```powershell
tensorboard --logdir outputs
```

Features enabled by default:

- Mixed-precision (AMP) on CUDA.
- Gradient clipping (`train.grad_clip_norm`).
- Cosine LR schedule with warmup (`scheduler.name=cosine`).
- Early stopping on `val/loss` (`train.early_stopping`).

---

## 5. Testing / evaluation

```powershell
python scripts/test.py --config configs/default.yaml `
    --checkpoint outputs/<run>/checkpoints/best.pt `
    --save-dir outputs/<run>/test_fused
```

Reports the metrics listed in `evaluation.metrics`:
`EN, MI, AG, SD, MLI, Qabf, SSIM, SCD, PSNR`.

---

## 6. Inference

Single pair:

```powershell
python scripts/infer.py --config configs/default.yaml `
    --checkpoint outputs/<run>/checkpoints/best.pt `
    --mri path\to\mri.png --pet path\to\pet.png `
    --output outputs\fused.png
```

Folder:

```powershell
python scripts/infer.py --config configs/default.yaml `
    --checkpoint outputs/<run>/checkpoints/best.pt `
    --mri data_MRI_PET\test\MRI --pet data_MRI_PET\test\PET `
    --output outputs\inference
```

Use `--device cpu` to force CPU inference. Input images of arbitrary
resolution are supported; they are reflection-padded to a multiple of
`inference.pad_to_multiple` (default 16) and cropped back afterwards.

---

## 7. Loss design

Since paired ground-truth fused images are unavailable for MRI–PET, we use a
fully unsupervised composite loss:

| Term         | Definition                                                          | Purpose                                       |
| ------------ | ------------------------------------------------------------------- | --------------------------------------------- |
| `intensity`  | `L1(fused, max(MRI, PET))`                                          | Preserve the brightest source per pixel       |
| `ssim`       | `1 - max(SSIM(fused, MRI), SSIM(fused, PET))`                       | Keep structural similarity to best source     |
| `gradient`   | `L1(∇fused, max(∇MRI, ∇PET))`                                       | Preserve sharper edges                        |
| `edge`       | `MSE(∇fused, max(∇MRI, ∇PET))`                                      | Stronger penalty on missed edges              |
| `perceptual` | `mean_l L1(VGG_l(fused), max(VGG_l(MRI), VGG_l(PET)))`              | Semantic feature preservation                 |

Weights are configured under `loss.weights`. Set a weight to `0` to disable
that term. The perceptual loss is automatically skipped when
`loss.perceptual_layers` is empty.

---

## 8. Extending the model

- **Add a new fusion stage**: implement a new `nn.Module` in
  [src/models/fusion.py](src/models/fusion.py) and wire it into
  [src/models/fusion_net.py](src/models/fusion_net.py).
- **Use a different encoder backbone**: swap the implementation in
  [src/models/encoder.py](src/models/encoder.py) and update `TAP_CHANNELS`. The
  fusion stages read channel counts from `encoder.tap_channels`, so the rest
  of the pipeline adapts automatically.
- **Add a new loss term**: add a new module under
  [src/losses/](src/losses/), then sum it inside
  [src/losses/fusion_loss.py](src/losses/fusion_loss.py) and expose its weight
  under `loss.weights` in [configs/default.yaml](configs/default.yaml).
- **Add a new metric**: implement a function in
  [src/metrics/fusion_metrics.py](src/metrics/fusion_metrics.py) and register
  it in `_METRIC_REGISTRY`.

---

## 9. Reproducibility

- Global RNGs seeded via `experiment.seed`.
- Optional `torch.backends.cudnn.deterministic = True` (toggle via
  `experiment.deterministic`).
- `config.yaml` snapshot saved next to each run for replay.
- All checkpoints contain the originating config.

---

## 10. Troubleshooting

- **Out of memory**: lower `train.batch_size`, `data.image_size`, or set
  `model.fusion.window_size=4`.
- **Slow first iteration**: ImageNet weights for VGG16 / MobileNetV3 are
  downloaded the first time; cache them locally with the `TORCH_HOME`
  environment variable.
- **`Qabf` returns 0**: install `scipy` (already in `requirements.txt`).
- **Different input sizes per pair**: not supported in batched training
  (images are resized to `data.image_size`). For inference, single-pair
  arbitrary resolution is supported.
