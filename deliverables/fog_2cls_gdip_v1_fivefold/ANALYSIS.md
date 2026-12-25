# fog_2cls_clean_v1 GDIP + YOLO11n 五折训练记录

## 1. 实验口径

- 日期：2026-12-25
- 数据：`awod_data/processed/fog_2cls_clean_v1/folds5_grouped_v1`
- 模型：YOLO11n（COCO 预训练，`yolo11n.pt`，SHA256 `0ebbc80d…7644ee1`）+ GatedDIP 前端
- 入口：`scripts/train_gdip_fivefold.py`（GDIP 联合训练，默认结构）
- GDIP：`encoder_preset=light`，`encoder_input_size=256`，`dark_channel_win=1`，`t0=0.01`，
  `identity_init=True`，`neutral_airlight=False`，其余默认
- 类别：`0: vehicle`、`1: person`
- 训练协议（与同环境原图基线一致）：`imgsz=640`、`epochs=100`、`batch=16`、`seed=0`、
  `patience=30`、`amp=True`、`optimizer=auto`（2 类时原生解析为 `AdamW(lr0=0.001667)`）、
  `mosaic=1.0`、`close_mosaic=10`
- GDIP 优化器：独立参数组 `gdip_weight`/`gdip_bias`，`gdip_lr=1e-4`，`warmup_gdip_epochs=0`；
  权重沿用原组衰减、偏置无衰减
- 选择方式：每折仅用 `val` 选择 `best.pt`，训练结束后用 `best.pt` 评测一次 `test`
- 环境：Python 3.11.18、PyTorch 2.14.1、Ultralytics 8.4.216、NVIDIA GeForce RTX 4070 Laptop GPU 8GB
- 对照基线：`deliverables/fog_2cls_clean_v1_fivefold_20261206`（同数据、同环境、同协议、`--no-gdip`）

## 2. 五折 test 结果

| Fold | Precision | Recall | mAP50 | mAP50-95 | vehicle mAP50 | person mAP50 | vehicle mAP50-95 | person mAP50-95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8675 | 0.7508 | 0.8348 | 0.5501 | 0.8851 | 0.7845 | 0.6058 | 0.4945 |
| 2 | 0.8685 | 0.7425 | 0.8362 | 0.5545 | 0.8791 | 0.7932 | 0.6049 | 0.5041 |
| 3 | 0.8807 | 0.6976 | 0.8049 | 0.5316 | 0.8806 | 0.7292 | 0.6012 | 0.4621 |
| 4 | 0.8472 | 0.7099 | 0.8087 | 0.5295 | 0.8743 | 0.7431 | 0.5942 | 0.4648 |
| 5 | 0.8960 | 0.7337 | 0.8416 | 0.5618 | 0.8881 | 0.7952 | 0.6123 | 0.5113 |
| **Mean ± Std** | **0.8720 ± 0.0180** | **0.7269 ± 0.0224** | **0.8252 ± 0.0171** | **0.5455 ± 0.0143** | **0.8814 ± 0.0053** | **0.7690 ± 0.0307** | **0.6037 ± 0.0066** | **0.4874 ± 0.0226** |

标准差为五折样本标准差（ddof=1）。

## 3. 与同环境原图基线的逐折配对比较

对照组 `fog_2cls_clean_v1_fivefold_20261206` 的 mAP50 为 `0.8295 ± 0.0174`，mAP50-95 为
`0.5476 ± 0.0166`。差异 = GDIP − 原图基线（百分点）；95% CI 由五折配对差值的 t 区间
（df=4, t=2.776）计算。

| 指标 | 原图基线 | GDIP | 平均变化 | 配对差值 95% CI | 逐折变化 (pp, GDIP − 基线) |
| --- | ---: | ---: | ---: | ---: | --- |
| Precision | 0.8765 | 0.8720 | -0.45 pp | [-2.51, +1.60] | -2.54, +0.08, +1.67, -1.64, +0.17 |
| Recall | 0.7303 | 0.7269 | -0.34 pp | [-1.88, +1.20] | +1.70, -0.34, -1.41, -0.39, -1.27 |
| mAP50 | 0.8295 | 0.8252 | **-0.43 pp** | **[-0.71, -0.14]** | -0.31, -0.15, -0.45, -0.45, -0.78 |
| mAP50-95 | 0.5476 | 0.5455 | -0.21 pp | [-0.59, +0.16] | -0.41, -0.01, -0.12, +0.11, -0.64 |
| vehicle mAP50 | 0.8822 | 0.8814 | -0.07 pp | [-0.35, +0.20] | -0.03, -0.27, +0.21, +0.03, -0.32 |
| vehicle mAP50-95 | 0.6032 | 0.6037 | +0.05 pp | [-0.29, +0.38] | -0.04, -0.23, +0.22, +0.41, -0.14 |
| person mAP50 | 0.7768 | 0.7690 | **-0.78 pp** | **[-1.37, -0.18]** | -0.58, -0.04, -1.10, -0.92, -1.23 |
| person mAP50-95 | 0.4921 | 0.4874 | -0.47 pp | [-1.11, +0.17] | -0.78, +0.21, -0.45, -0.20, -1.13 |

**结论**：本次默认配置的 GDIP 端到端联合训练没有带来提升。mAP50 略有但一致的下降
（-0.43 pp，五折全部为负，95% CI 不含 0），主要来自 person mAP50（-0.78 pp）；mAP50-95、
Precision、Recall 以及 vehicle 指标与基线接近，差异的 95% CI 跨 0。该结果不能支持
“GDIP 提升 AWOD 雾天检测精度”的结论；只说明了门控/滤波器能够脱离恒等初值学习。

## 4. 门控学习情况

`metrics/foldK_gates.json` 的五折 test 均值（初始恒等门控为 identity 0.90、其余 0.05）：

| wb | gamma | identity | sharpening | defog | contrast | tone |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.068 | 0.120 | 0.876 | 0.241 | 0.063 | 0.275 | 0.142 |

sharpening、contrast、tone、gamma 明显偏离初值，identity 略降，defog/wb 变化很小。
门控确实在训练，但未转化为检测精度收益。逐轮验证门控见各折 `train/foldK/gdip_gates.csv`。

## 5. 训练过程与可复现性说明

- 五折 `results.csv` 均为 100 行完整 epoch；每折 `complete.json` 记录了结果、配置、门控、
  YOLO 联合权重与伴随 GDIP 权重的 SHA256 摘要，`test_summary.json/csv` 汇总实际完成折。
- **8GB 显存 / Windows WDDM 适配**：在 RTX 4070 Laptop 8GB 上，Ultralytics 8.4.216 每轮末尾的
  `empty_cache()` 在 WDDM 下会让下一轮 `cudaMalloc` 失败；本地以 wrapper 将 `GDIPDetectionTrainer._clear_memory`
  改为仅 `gc.collect()`（保留 PyTorch 缓存池），并使用 `--workers 1` 控制每个 DataLoader worker
  的系统提交内存，同时关闭了不必要的后台 GPU 应用。这些只影响内存/并行调度，
  **模型结构、数据、损失、优化器、学习率、batch、epochs 等训练超参数均未改变**。
- fold1 曾因 Windows 显存/提交内存问题中途暂停，多次从 `last.pt` 续训（沿用优化器、EMA、
  scheduler 状态），最终 100 轮完整；fold3 在 epoch99 的 backward 卡死，从 epoch98 的 `last.pt`
  续训完成剩余 2 轮。每折均验证了 `results.csv` 的 epoch 1–100 连续。
- fold1 训练结束后，Ultralytics `final_eval()` 的 dummy warmup 使用未初始化的 `torch.empty`
  输入，NaN 进入 GatedDIP tone 分支导致 gather 越界（设备端 assert，仅影响 warmup）。
  已修复 `core/dehaze/gdip.py` 的 `forward_with_details`：先 `torch.nan_to_num` 再 clamp，
  对真实 [0,1] 输入完全不变，并增加回归测试。修复后用已保存的 100 轮产物补写
  `trained.json` 并正常完成 fold1 的留出 test 评测；其余折不受影响。
- 验证：该环境下 `python -m unittest discover -s tests -v` 43 项测试全部通过。
- 权重：`train/foldK/weights/best.pt`、`last.pt` 为含 GDIP 的联合模型（已由 Ultralytics
  剥离优化器并 half）；`best_gdip.pt`、`last_gdip.pt` 为独立 GDIP 伴随权重。

## 6. 产物

- 汇总：`test_summary.json`、`test_summary.csv`、`gdip_results_summary.png`
- 每折：`metrics/foldK.json`、`metrics/foldK_gates.json`、`test/foldK/gdip_preview.jpg`
- 训练：`train/foldK/{args.yaml,optimizer.json,results.csv,gdip_gates.csv,trained.json,complete.json,weights/}`
- 配置：`experiment_config.json`
