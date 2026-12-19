import numpy as np

from src.data.labels import IGNORE_INDEX, PALETTE, MaskDecoder, colorize

ROAD, CAR, TRUCK, POLE, BUILDING = 0, 13, 14, 5, 2


def _blocks(ids, h=12, w=12):
    """Horizontal stripes of pure palette colours -> (rgb, ids)."""
    lab = np.concatenate([np.full((h, w), i, np.uint8) for i in ids], axis=0)
    return PALETTE[lab].copy(), lab


def test_pure_colours_decode_exactly():
    rgb, lab = _blocks([0, 2, 8, 10, 13, 11])
    assert (MaskDecoder()(rgb) == lab).all()


def test_jpeg_like_noise_is_tolerated():
    rgb, lab = _blocks([0, 2, 8, 10, 13, 11])
    noisy = np.clip(rgb.astype(int) + np.random.default_rng(0).integers(-4, 5, rgb.shape), 0, 255).astype(np.uint8)
    assert (MaskDecoder()(noisy) == lab).mean() > 0.99


def test_void_colours_become_ignore():
    rgb = np.zeros((10, 10, 3), np.uint8)           # unlabeled
    rgb[:5] = (81, 0, 81)                           # ground
    assert (MaskDecoder()(rgb) == IGNORE_INDEX).all()


def test_car_black_blend_is_not_truck():
    # car region | 1-px blended edge (0,0,71) == truck colour | black void
    rgb = np.zeros((16, 16, 3), np.uint8)
    rgb[:, :7] = PALETTE[CAR]
    rgb[:, 7] = (0, 0, 71)
    out = MaskDecoder()(rgb)
    assert not (out == TRUCK).any()
    assert (out[:, :7] == CAR).all() and (out[:, 8:] == IGNORE_INDEX).all()


def test_solid_truck_region_is_kept():
    rgb = np.zeros((16, 16, 3), np.uint8)
    rgb[2:14, 2:14] = PALETTE[TRUCK]
    out = MaskDecoder()(rgb)
    assert (out[4:12, 4:12] == TRUCK).all()


def test_thin_pole_survives():
    rgb, _ = _blocks([BUILDING], h=16, w=16)
    rgb[:, 8] = PALETTE[POLE]                       # 1-pixel-wide pole
    out = MaskDecoder()(rgb)
    assert (out[:, 8] == POLE).all()


def test_blended_boundary_goes_to_a_neighbouring_class():
    rgb, _ = _blocks([0, 8], h=8, w=8)               # road above vegetation
    rgb[7] = (rgb[6].astype(int) + rgb[8].astype(int)) // 2   # 50/50 blended row
    out = MaskDecoder()(rgb)
    assert set(np.unique(out[7])) <= {0, 8}


def test_colorize_roundtrip():
    lab = np.array([[0, 13], [255, 10]], np.uint8)
    rgb = colorize(lab)
    assert (rgb[0, 1] == PALETTE[13]).all() and (rgb[1, 0] == 0).all()
