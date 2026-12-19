| model | seeds | params_M | GMACs | val_mIoU_% | pixel_acc_% | mean_acc_% | small_obj_mIoU_% | category_mIoU_% | s_per_epoch | train_min | latency_bs1_ms | img_per_s_bs8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| U-Net (CNN) | 3 | 7.76 | 4.54 | 53.2 ± 0.6 | 89.8 ± 0.3 | 66.0 ± 1.6 | 41.3 ± 0.3 | 77.1 ± 0.2 | 7.3 ± 0.0 | 36.9 ± 0.1 | 2.24 ± 0.02 | 593 ± 2 |
| SegFormer-style (Transformer) | 3 | 7.70 | 1.15 | 48.2 ± 0.7 | 88.2 ± 0.5 | 61.8 ± 1.5 | 34.9 ± 0.5 | 74.0 ± 0.5 | 7.7 ± 0.2 | 38.8 ± 0.8 | 6.41 ± 0.18 | 1115 ± 27 |
| Plain ViT (ablation) | 1 | 7.06 | 3.27 | 35.4 | 85.0 | 44.9 | 19.0 | 67.2 | 10.5 | 52.3 | 4.55 | 608 |
