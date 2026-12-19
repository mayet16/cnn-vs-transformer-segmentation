# CNN vs. Transformer — semantic segmentation on Cityscapes

M2 VIBOT · Machine Learning & Deep Learning (Prof. Joaquin Rodriguez)

## Introduction

This project compares a convolutional architecture against two transformer architectures
on the same task, dataset, and training protocol: **semantic segmentation** on a
**96×256, 19-class** Kaggle release of **Cityscapes** (2,975 train / 500 val images).

| | model | file | params | role |
|---|---|---|---|---|
| A | U-Net (CNN) | [`src/models/unet.py`](src/models/unet.py) | 7.76 M | convolutional baseline |
| B | SegFormer-style hierarchical transformer | [`src/models/segformer.py`](src/models/segformer.py) | 7.70 M | main transformer |
| B′ | plain ViT, 8×8 patches | [`src/models/vit_seg.py`](src/models/vit_seg.py) | 7.06 M | ablation — no conv inductive bias at all |

Every model is written from scratch — including the attention mechanism itself
([`src/models/layers.py`](src/models/layers.py), built from `nn.Linear` / `nn.Conv2d` /
`nn.LayerNorm` / matmul / softmax, no `nn.MultiheadAttention`) — and no pretrained weights
are used anywhere. All three are matched to roughly the same parameter budget (7–7.8M) so
the comparison isolates architecture, not model size.

## Architecture

**A — U-Net** (Ronneberger et al., 2015): classic convolutional encoder-decoder.

```
96x256 --enc--> 48x128 --> 24x64 --> 12x32 --> 6x16 (bottleneck) --dec--> 96x256
```

Each decoder stage upsamples ×2 and concatenates the encoder feature map of the same
resolution (skip connection) before two 3×3 conv-BN-ReLU layers. Purely local receptive
fields, resolution recovered via skip connections.

**B — SegFormer-style transformer** (Xie et al., 2021): hierarchical "Mix Transformer"
encoder, lightweight all-MLP decoder.

```
96x256 --stage1--> 24x64 --stage2--> 12x32 --stage3--> 6x16 --stage4--> 3x8
         (overlapping patch embed, stride 4/2/2/2, each followed by N transformer blocks)
```

Every stage halves resolution via an *overlapping* conv patch embedding (keeps local
continuity, unlike ViT's non-overlapping patches), then runs efficient self-attention +
Mix-FFN blocks. The decoder projects every stage's tokens to one shared dimension,
upsamples all four to 1/4 resolution, concatenates, fuses with a linear layer, classifies,
then bilinear-upsamples ×4 back to 96×256.

**B′ — plain ViT** (Dosovitskiy et al., 2021), ablation: non-overlapping 8×8 patches →
linear embedding (a stride-8 conv) + learned positional embeddings → 8 identical
transformer blocks at **one fixed resolution** (12×32 tokens) → reshape to a feature map →
3×3 conv + 1×1 classifier → bilinear upsample ×8. No convolutional inductive bias and no
multi-scale structure anywhere inside the encoder — this is the "pure transformer" point
in the comparison, isolating what the SegFormer's hierarchy + overlap actually buys you.

## Pipeline

```
raw Cityscapes PNGs (train/img, train/label, val/img, val/label)
        │  scripts/prepare_data.py
        ▼
MaskDecoder (src/data/labels.py) — robust colour -> class-id decoding
        │  (labels are lossy-compressed colour images, not clean class ids —
        │   boundaries blend colours; a naive nearest-colour lookup invents
        │   classes along every edge. See docs/figures/data_decoding.png.)
        ▼
cache/*.npy  (decoded once, reused across all runs — not committed, rebuildable)
        │  src/data/dataset.py  -> CityscapesPairs: returns un-normalised [0,1] images
        ▼
src/data/transforms.py — GPU-batched augmentation (flip / zoom / translation as one
        affine warp, same sampling grid for image + label so they stay pixel-aligned;
        brightness/contrast/saturation on the image only)
        ▼
model (U-Net / SegFormer / ViT)  -->  src/losses.py: weighted cross-entropy + soft Dice
        (ignoring label 255 = void)
        ▼
src/train.py — one shared training loop (AMP, checkpoint every epoch, --resume, CSV log)
        ▼
src/evaluate.py — confusion matrix -> mIoU, pixel acc, per-class / small-object /
        category IoU, + speed benchmark
        ▼
scripts/compare.py — aggregates every run into results/ (tables + figures)
```

**Data sanity check** — class frequency is heavily imbalanced (road/building/vegetation
dominate), and label decoding needs to be boundary-aware or it hallucinates classes:

<p align="center">
  <img src="docs/figures/data_class_freq.png" width="440">
  <img src="docs/figures/data_decoding.png" width="440">
</p>

## Results

Final val-set numbers (U-Net and SegFormer averaged over 3 seeds, ViT 1 seed — it is an
ablation, not a main comparison arm):

| model | params (M) | GMACs | val mIoU (%) | pixel acc (%) | small-obj mIoU (%) | latency bs1 (ms) | img/s bs8 |
|---|---|---|---|---|---|---|---|
| U-Net (CNN) | 7.76 | 4.54 | **53.2 ± 0.6** | 89.8 ± 0.3 | **41.3 ± 0.3** | 2.24 ± 0.02 | 593 ± 2 |
| SegFormer-style (Transformer) | 7.70 | **1.15** | 48.2 ± 0.7 | 88.2 ± 0.5 | 34.9 ± 0.5 | 6.41 ± 0.18 | **1115 ± 27** |
| Plain ViT (ablation) | 7.06 | 3.27 | 35.4 | 85.0 | 19.0 | 4.55 | 608 |

At matched parameter count, the **CNN wins on accuracy** (+5 mIoU over the transformer,
especially on small objects, where local inductive bias helps most) while the
**transformer wins on compute and throughput** (4× fewer GMACs, ~2× images/sec) —
removing all convolutional structure (plain ViT) costs another ~13 mIoU on top of that.
Full numbers: [`results/summary.md`](results/summary.md), per-class breakdown:
[`results/per_class_iou.csv`](results/per_class_iou.csv).

<p align="center">
  <img src="results/fig_training_curves.png" width="440">
  <img src="results/fig_speed_accuracy.png" width="440">
</p>
<p align="center">
  <img src="results/fig_per_class_iou.png" width="440">
  <img src="results/fig_qualitative.png" width="440">
</p>
<p align="center">
  <img src="results/fig_confusion_unet.png" width="290">
  <img src="results/fig_confusion_segformer.png" width="290">
  <img src="results/fig_confusion_vit.png" width="290">
</p>

**Live demo** — predictions on a photo and on a live camera frame:

<p align="center">
  <img src="results/demo_photo.png" width="440">
  <img src="results/demo_live.png" width="440">
</p>

## Getting started

```bash
# 1. clone, then get the Cityscapes mini release into train/ and val/ yourself
#    (train/img, train/label, val/img, val/label — not included in this repo)
python3 -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA version
pip install -r requirements.txt
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 2. tests (CPU, ~1 min)
python3 -m pytest -q tests

# 3. decode labels into cache/ (~1 min)
python3 scripts/prepare_data.py
python3 scripts/data_check.py          # -> docs/figures/data_decoding.png, data_class_freq.png
```

Reproduce the full protocol (idempotent — re-running skips finished runs and resumes
interrupted ones):

```bash
python3 scripts/run_experiments.py sanity    # tests + every model must overfit 10 images to >=95% pixel acc
python3 scripts/run_experiments.py sweep     # LR sweep: 3 LRs x 3 models x 100 epochs, scored on the tune split
python3 scripts/run_experiments.py final     # 300 epochs: U-Net & SegFormer x seeds 42/1/2, ViT x seed 42
python3 scripts/run_experiments.py eval      # val metrics (once!) + speed benchmark -> results/ tables & figures
```

Single commands, if you need them:

```bash
python3 -m src.train --config configs/unet.yaml                                  # -> runs/unet_s42/
python3 -m src.train --config configs/segformer.yaml --set seed=1 optim.lr=1e-3 --name segformer_try
python3 -m src.train --config configs/unet.yaml --resume                          # continue runs/unet_s42
python3 -m src.evaluate --run runs/unet_s42 --split tune                          # tune split: as often as you like
python3 -m src.evaluate --run runs/unet_s42 --split val --benchmark               # val: final numbers only
python3 scripts/compare.py                                                        # tables + figures -> results/
python3 scripts/demo.py --runs runs/unet_s42 runs/segformer_s42 --random 3        # side-by-side predictions
```

Each `runs/<name>/` holds `config.yaml` (resolved), `meta.json` (git commit, GPU, params),
`log.csv` (loss, tune mIoU, epoch time, memory per epoch), `last.pt`, `best.pt` and
`summary.json`. `results/` (tables and figures) is committed; checkpoints under `runs/`
are not.

## Layout

```
configs/            base.yaml (shared protocol) + unet.yaml / segformer.yaml / vit.yaml
src/data/           labels.py (palette + robust mask decoder), dataset.py, transforms.py (GPU augmentation)
src/models/         unet.py, segformer.py, vit_seg.py, layers.py (attention by hand), build_model()
src/losses.py       weighted CE + Dice (ignore 255)
src/metrics.py      confusion matrix -> mIoU, pixel acc, per-class / small-object / category IoU
src/train.py        ONE training loop for every model (AMP, checkpoint every epoch, --resume, CSV log)
src/evaluate.py     val/tune evaluation + shared speed benchmark()
scripts/            prepare_data.py, data_check.py, run_experiments.py, compare.py, demo.py
notebooks/demo.ipynb  live demo
splits/             train.txt (2675) / tune.txt (300)
docs/figures/       data sanity-check figures
results/            final tables + figures (committed) — see Results above
tests/              34 CPU tests (decoder, models, attention vs reference, augmentation alignment, metrics, loss, train/resume/eval)
train/ val/         raw data (not in git)  ·  cache/ decoded arrays (not in git)  ·  runs/ checkpoints (not in git)
```

## Ground rules

- Val is the **test set**: use it once per final model. Tune and select only on `splits/tune.txt`.
- Do not change `configs/base.yaml` for one model only; per-model changes go in that model's YAML and are reported.
- Every number in the report should trace back to a `runs/<name>/` directory, which records its config, commit and seed.
