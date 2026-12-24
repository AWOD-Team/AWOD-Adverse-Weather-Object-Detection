# fog_2cls_clean_v1 原图五折训练记录

## 1. 实验口径

- 日期：2026-12-06
- 数据：`awod_data/processed/fog_2cls_clean_v1/folds5_grouped_v1`
- 实际图片：`awod_data/processed/fog_2cls_clean_v1/images`
- 模型：YOLO11n，初始权重 `yolo11n.pt`
- 训练方式：`scripts/train_gdip_fivefold.py --no-gdip`
- 类别：`0: vehicle`、`1: person`
- 协议：640 输入、100 epochs、batch 16、seed 0、patience 30、AMP
- 选择方式：每折仅用 `val` 选择 `best.pt`，训练结束后评测一次 `test`
- 五折训练相互独立，每折均从同一 COCO YOLO11n 权重重新开始

本次训练使用原始雾图，不叠加去雾、MSRCR 或 GDIP。该结果作为后续同环境 GDIP 实验的直接对照。

## 2. 五折 test 结果

| Fold | Precision | Recall | mAP50 | mAP50-95 | vehicle mAP50 | person mAP50 | vehicle mAP50-95 | person mAP50-95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8929 | 0.7339 | 0.8379 | 0.5542 | 0.8854 | 0.7903 | 0.6061 | 0.5023 |
| 2 | 0.8677 | 0.7459 | 0.8377 | 0.5546 | 0.8818 | 0.7936 | 0.6072 | 0.5020 |
| 3 | 0.8640 | 0.7116 | 0.8093 | 0.5328 | 0.8784 | 0.7403 | 0.5990 | 0.4666 |
| 4 | 0.8636 | 0.7138 | 0.8132 | 0.5285 | 0.8740 | 0.7524 | 0.5901 | 0.4668 |
| 5 | 0.8943 | 0.7465 | 0.8494 | 0.5681 | 0.8913 | 0.8075 | 0.6137 | 0.5226 |
| **Mean ± Std** | **0.8765 ± 0.0157** | **0.7303 ± 0.0169** | **0.8295 ± 0.0174** | **0.5476 ± 0.0166** | **0.8822 ± 0.0066** | **0.7768 ± 0.0289** | **0.6032 ± 0.0090** | **0.4921 ± 0.0246** |

## 3. 与历史原图基线比较

历史原图基线 `awod_yolo11n_fog5fold_v2`：

- mAP50：`0.8240 ± 0.0152`
- mAP50-95：`0.5452 ± 0.0136`

本次当前环境原图基线：

- mAP50：`0.8295 ± 0.0174`
- mAP50-95：`0.5476 ± 0.0166`

变化：

- mAP50：`+0.55` 个百分点
- mAP50-95：`+0.24` 个百分点

逐折 mAP50 在 4/5 折上升，Fold 3 小幅下降。两次均为原图训练，但训练环境、软件版本及 dataloader 设置（`cache`、`workers`）均有差异，不能把这点变化单独归因于版本或当作算法收益。后续 GDIP 实验应与本次同环境原图基线比较。

## 4. 产物

- 五折汇总：`test_summary.json`、`test_summary.csv`
- 每折权重：`train/foldN/weights/best.pt`、`last.pt`
- 每折指标：`metrics/foldN.json`
- 完整标记：`train/foldN/complete.json`
- 实验配置：`experiment_config.json`
