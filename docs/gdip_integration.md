# AWOD 的 GDIP 与 YOLO11n 联调接口

## 模型和数据流

[GDIP 参考实现](https://github.com/Gatedip/GDIP-Yolo)的七个分支在本项目由 [GatedDIP](../core/dehaze/gdip.py) 实现。联合模型 [GDIPDetectionModel](../core/dehaze/gdip_yolo.py) 继承 Ultralytics 的 DetectionModel，保留原始 model.* 权重名，新增 gdip.*。首次构造时先让 YOLO 通过虚拟前向确定步幅，然后挂载 GDIP。

```text
原始 RGB → Ultralytics 数据增强、缩放和填边 → [0,1] BCHW
    → GDIP (FP32) → 恢复输入 dtype → YOLO11n → 检测损失
          └─ 七维门控（仅记录时 detach）
```

- 张量前向沿用原生 YOLO 输出。传入训练批次字典时沿用原生框回归、分类和 DFL 损失。GDIP 没有额外重建损失。
- `model.last_gates` 只对应最近一次前向，不写入权重。顺序为 wb、gamma、identity、sharpening、defog、contrast、tone。各门控独立，合计不要求为 1。初始恒等门控约 0.90，末端归一化仍可能改变图像亮度。
- 主干可使用 AMP。通过父模块转换精度时，GDIP 参数和浮点缓冲区从原值保留 FP32，同时跟随设备和内存布局。
- 通过 `core.dehaze` 惰性导入联合模型、训练器和验证器。只使用 RetinexBDCP 时无需导入 Torch 或 Ultralytics。

## 实验接口与对照

[五折入口](../scripts/train_gdip_fivefold.py)的 `parse_args(argv)` 解析配置，`run(args)` 管理各折。相对路径以仓库根目录为准。默认检查根目录下的 COCO YOLO11n 权重 `yolo11n.pt`，也可用 `--model` 指向可信的现有文件。权重缺失时停止，不下载或替换规模。每折重新加载同一初始权重。

`--data-root` 指向原图数据集下的 folds5_grouped_v1。默认使用 fog_2cls_clean_v1，夜间使用 night_2cls_clean_v2。选择单折也会校验全部五折。图像按文件名标识，核对 0=vehicle、1=person、标签存在性、折内互斥及每张图恰好进入一次 test。该校验不能发现不同文件名下的重复图。禁止混入离线增强图。

| 项目 | 默认值与约定 |
|---|---|
| YOLO 与对照组 | 两者均使用 optimizer=auto、mosaic=1.0、close_mosaic=10、lr0=0.001、imgsz=640、batch=16、seed=0、AMP 开启 |
| 学习率 | auto 由原生框架决定实际优化器与主干学习率。GDIP 独立基准学习率 0.0001，权重沿用原组衰减，偏置无衰减，两组从零热身并跟随调度。MuSGD 下 GDIP 不使用 Muon |
| 前端 | light 编码器，输入 256，暗通道窗口 1。可选 paper 编码器、其他奇数窗口、通道中性大气光 |
| 训练策略 | 默认全网联合训练。warmup_gdip_epochs 仅控制前若干轮冻结 YOLO 可训练参数及 BN 统计，和优化器的学习率热身互相独立 |
| 对照与消融 | `--no-gdip` 使用原生检测模型。前端消融支持 `--no-gates`、`--no-normalize-branches`、`--no-identity-init`、`--neutral-airlight`。不同实验使用独立输出目录 |

[训练器和验证器](../core/dehaze/gdip_trainer.py)接收独立的 gdip_kwargs、gdip_lr 和 warmup_gdip_epochs 参数，不向原生配置解析器传递自定义字段。每折限一个设备。不同进程可在同一主机分卡运行不同折，折目录使用独立锁，共享元数据短暂加锁。夜间多个清单共用标签缓存，构造数据集时串行访问该缓存。没有实现单折 DDP。

## 保存、恢复与推理

- `experiment_config.json` 记录初始权重摘要、清单与标签摘要、环境、检测配置及 GDIP 参数。每折的 `optimizer.json` 记录实际优化器、设备、AMP 和分组基础学习率。原生 `results.csv` 记录逐轮学习率。
- 原生 `weights/best.pt` 和 `last.pt` 是包含 GDIP 的联合模型。训练过程保存 EMA 快照时同步导出相应的 `best_gdip.pt` 和 `last_gdip.pt`。伴随文件含 state_dict、gdip_kwargs、从 0 起算的 epoch 和版本信息。纯 YOLO 对照不产生 GDIP 文件。
- 联合权重只加载可信来源文件，环境中需能导入本项目的 core 包。独立 GDIP 文件可用 `GDIPDehazer(weights=path)` 安全加载，自动恢复存档选项。旧版纯 state_dict 需显式提供非默认参数。NumPy 接口默认 RGB uint8，OpenCV 图像选择 `color_order="BGR"`。
- `AWODPipeline` 自动识别联合检测器并禁用外置增强。此时 `enhanced_img` 返回交给检测器的原图，内部 GDIP 耗时计入 detect_ms。显式启用第二个增强器会报错。分离部署时的 uint8 往返及填边顺序可能影响输出，正式评测使用联合模型。
- 已存在的折默认受保护。`--skip-existing` 仅跳过已完成且产物摘要匹配的折。`--resume` 对中断的训练使用保留优化器状态的 last.pt。原生训练结束会剥离优化器，若存在校验通过的 trained.json 则可继续未完成的留出评测。完成后 complete.json 记录产物摘要。配置不一致或文件损坏时停止。

## 评测与验收

训练期间按验证集选择最佳权重。验证器在后端预热后从实际执行前向的 EMA 或 PyTorch 模型采集门控，按图片累积和与平方和，写入每折 gdip_gates.csv。epoch 从 1 开始，门控标准差使用总体口径。

[留出评测](../scripts/gdip_evaluation.py)每折只用最佳权重评测一次 test。metrics/foldK.json 保存检测指标，foldK_gates.json 保存门控统计。test/foldK/gdip_preview.jpg 展示评测顺序首、中、末三张的填边输入、增强结果、门控值和同一次前向的检测框。预览仅绘制置信度至少 0.25 的框，不改变指标计算。test_summary.json 和 test_summary.csv 汇总实际完成的折，跨折标准差使用样本口径，只有一折时留空。某类没有可评估目标时该类指标留空。

[集成测试](../tests/test_gdip_yolo.py)从本地 YAML 构造随机初始化的真实 YOLO11n 网络，在临时目录生成两种格式的分组清单、随机图和标签，覆盖联合训练、恢复、对照、评测及预览。合成指标没有精度含义。本机验证目标为 Ultralytics 8.4.138，另一环境 8.4.216 需单独执行同一套测试后确认兼容性。
