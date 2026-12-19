import numpy as np
import pytest
import torch

from src.config import load_config
from src.data.labels import CLASS_NAMES
from src.data.transforms import GpuAugment
from src.losses import SegLoss, class_weights_from_counts
from src.metrics import SegMetrics, metrics_from_confusion
from src.models import build_model


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("name", ["unet", "segformer", "vit"])
@pytest.mark.parametrize("hw", [(96, 256), (100, 250)])
def test_model_contract(name, hw):
    model = build_model(load_config(f"configs/{name}.yaml"))
    x = torch.randn(2, 3, *hw, requires_grad=False)
    y = model(x)
    assert y.shape == (2, 19, *hw)
    y.mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_param_counts_are_matched():
    n = {k: sum(p.numel() for p in build_model(load_config(f"configs/{k}.yaml")).parameters())
         for k in ("unet", "segformer", "vit")}
    assert max(n.values()) / min(n.values()) < 1.15, n


def test_attention_is_hand_written():
    model = build_model(load_config("configs/segformer.yaml"))
    assert not any(isinstance(m, torch.nn.MultiheadAttention) for m in model.modules())


# ------------------------------------------------------------------ augmentation
def test_augment_keeps_image_and_label_aligned():
    torch.manual_seed(0)
    lab = torch.zeros(4, 96, 256, dtype=torch.long)
    lab[:, :, 128:] = 1                                    # left half 0, right half 1
    lab[:, :48, :] += 2                                    # top half +2 -> 4 quadrants
    img = (lab.float() / 3).unsqueeze(1).repeat(1, 3, 1, 1)  # image encodes the label
    aug = GpuAugment(hflip=0.5, scale=(0.75, 1.5), brightness=0, contrast=0, saturation=0)
    img2, lab2 = aug(img, lab)
    valid = lab2 != 255
    recon = (img2[:, 0] * 3).round().long()
    assert (recon[valid] == lab2[valid]).float().mean() > 0.97
    assert valid.float().mean() > 0.5


def test_augment_identity_when_disabled():
    img, lab = torch.rand(2, 3, 96, 256), torch.randint(0, 19, (2, 96, 256))
    img2, lab2 = GpuAugment(hflip=0, scale=(1, 1), brightness=0, contrast=0, saturation=0)(img, lab)
    assert torch.equal(lab, lab2) and torch.allclose(img, img2)


def test_hflip_is_exact_for_labels():
    lab = torch.randint(0, 19, (1, 96, 256))
    aug = GpuAugment(hflip=1.0, scale=(1, 1), brightness=0, contrast=0, saturation=0)
    _, lab2 = aug(torch.rand(1, 3, 96, 256), lab)
    assert torch.equal(lab2, lab.flip(-1))


# ------------------------------------------------------------------ metrics
def test_metrics_perfect_and_ignore():
    t = torch.randint(0, 19, (2, 32, 32))
    t[:, :4] = 255
    m = SegMetrics()
    pred = t.clone()
    pred[t == 255] = 3                                    # predictions on ignored pixels don't count
    m.update(pred, t)
    out = m.compute()
    assert out["mIoU"] == pytest.approx(1.0) and out["pixel_acc"] == pytest.approx(1.0)


def test_metrics_known_confusion():
    cm = np.zeros((19, 19), np.int64)
    cm[0, 0], cm[0, 1], cm[1, 1] = 6, 2, 2              # road: 6/8 ; sidewalk: 2/4
    out = metrics_from_confusion(cm)
    assert out["per_class_iou"]["road"] == pytest.approx(6 / 8)
    assert out["per_class_iou"]["sidewalk"] == pytest.approx(2 / 4)
    assert out["per_class_iou"]["sky"] is None            # absent everywhere -> excluded
    assert out["mIoU"] == pytest.approx((6 / 8 + 2 / 4) / 2)
    assert out["per_category_iou"]["flat"] == pytest.approx(1.0)  # road/sidewalk confusion is within "flat"
    assert len(out["per_class_iou"]) == len(CLASS_NAMES)


# ------------------------------------------------------------------ loss
def test_loss_ignores_255_and_is_finite():
    logits = torch.randn(2, 19, 16, 16, requires_grad=True)
    target = torch.randint(0, 19, (2, 16, 16))
    target[0] = 255
    loss, parts = SegLoss()(logits, target)
    loss.backward()
    assert torch.isfinite(loss) and {"ce", "dice"} <= parts.keys()
    assert logits.grad[0].abs().sum() == 0               # no gradient flows from ignored pixels
    # changing logits only on ignored pixels must not change the loss
    l2 = logits.detach().clone()
    l2[0] += 100 * torch.randn_like(l2[0])
    assert SegLoss()(l2, target)[0].item() == pytest.approx(loss.item(), rel=1e-5)


def test_class_weights_normalised():
    counts = np.array([1000, 500, 100, 10, 1] + [50] * 14)
    for method in ("none", "median_freq", "sqrt_median_freq", "enet"):
        w = class_weights_from_counts(counts, method, max_weight=1e9).numpy()
        freq = counts / counts.sum()
        assert (freq * w).sum() == pytest.approx(1.0, rel=1e-4)
        if method != "none":
            assert w[4] > w[0]                             # rarer class -> larger weight


# ------------------------------------------------------------------ config
def test_cli_overrides_parse_numbers():
    cfg = load_config("configs/segformer.yaml", ["optim.lr=6e-4", "seed=7", "model.depths=[1,1,1,1]",
                                                 "train.amp=off", "data.cache_dir=/tmp/x"])
    assert cfg["optim"]["lr"] == 6e-4 and isinstance(cfg["optim"]["lr"], float)
    assert cfg["seed"] == 7 and cfg["model"]["depths"] == [1, 1, 1, 1]
    assert cfg["train"]["amp"] is False                                 # YAML reads "off" as a boolean
    assert cfg["model"]["embed_dims"] == [64, 128, 256, 384]           # untouched keys survive the merge
    assert cfg["loss"]["dice_weight"] == 0.5                           # inherited from base.yaml


def test_amp_setting_parsing():
    from src.utils import amp_dtype
    cpu = torch.device("cpu")
    for ok in ("auto", "bf16", "fp16", "off", True, False, "on", "fp32"):
        assert amp_dtype(ok, cpu) is None                              # CPU always runs fp32
    with pytest.raises(ValueError):
        amp_dtype("fp8", cpu)                                          # typos fail loudly, on any device


def test_final_run_naming():
    from src.config import is_final_run
    assert is_final_run("unet_s42") and is_final_run("segformer_s1")
    for name in ("overfit10_unet", "sweep_unet_lr1e-3", "segformer_try", "unet_s42_old"):
        assert not is_final_run(name)


# ------------------------------------------------------------------ attention
def test_hand_written_attention_matches_reference():
    """Our softmax(QK^T/sqrt(d))V must equal PyTorch's reference implementation (used here only as an oracle)."""
    import torch.nn.functional as F
    from src.models.layers import MultiHeadSelfAttention
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(dim=64, num_heads=4).eval()
    x = torch.randn(2, 30, 64)
    B, N, C, h = 2, 30, 64, 4
    q = attn.q(x).reshape(B, N, h, C // h).transpose(1, 2)
    k, v = attn.kv(x).reshape(B, N, 2, h, C // h).permute(2, 0, 3, 1, 4)
    ref = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
    assert torch.allclose(attn(x), attn.proj(ref), atol=1e-5)
