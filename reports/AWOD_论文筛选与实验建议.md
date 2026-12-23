# AWOD 下一轮论文筛选与最小对照实验

**只够做一次模型改造时，先做夜间 YOLA。雾天先验证窄行人，再决定是否投入非均匀造雾。** 选择依据依次是两类检测收益、现有数据能否提供所需监督、能否在 YOLO11n 上隔离变量。沿用分场景训练，未假设需要一个模型同时处理两域。

## 1　五折结果和新检查

[历史五折汇报](../docs/第二次汇报报告.md)中，雾天原图和第一版去雾的 mAP50–95 同为 54.52%，第二版为 54.14%。夜间从 41.56% 到 41.49%，车辆 AP50–95 下降 0.50 个百分点，行人上涨 0.36 个百分点。按[原图](../deliverables/awod_yolo11n_night5fold_v2/results/test_summary.csv)和[增强](../deliverables/night_2cls_enhanced_msrcr_v1_fivefold_20261126/test_summary.csv)逐折比较，车辆 AP50–95 在 4/5 折下降。夜间 Fold 2 车辆 AP50 从 62.02% 降至 57.71%，整体 AP50 下降 1.80 个百分点。用这折复盘失败样本，不据此选择最优配置。

在仓库根目录执行 `python reports/awod_screen_audit.py` 可复查以下统计。只用两个原图数据集的 Fold 1 训练清单，按长边等比缩放至 640 估算框尺寸，未模拟 Mosaic 或裁剪。

|场景与类别|框数|宽度中位数 px|宽 <16 px|面积 <1024 px²|
|---|---:|---:|---:|---:|
|雾天车辆|18,608|42.4|6.9%|38.8%|
|雾天行人|3,758|26.7|31.4%|41.1%|
|夜间车辆|2,222|64.2|4.8%|27.4%|
|夜间行人|9,993|23.7|35.0%|42.7%|

- **雾天优先按宽度分组。** 两类小面积框占比只差约 2.3 个百分点，窄框占比却差 24.5 个百分点。尺寸分布不能证明漏检，尤其要区分框偏移和完全没检出。
- **夜间同时存在车辆样本少和亮区扩张。** 1,695 张训练图中仅 685 张含车。按文件名排序，用随机种子 0 从含车图抽 100 张，将每张图所有车辆框内灰度 ≥250 的像素比例按图平均，原图 1.40%，MSRCR 后 3.48%，87 张上升。重叠区域按框重复计数，亮区可能包括车身和背景。这个检查没有车灯掩码，也没做预测匹配，不能归因于车灯或断定过曝导致掉点。
- **两场景的少数类恰好相反。** 若要调整采样，雾天提高含行人图的采样率，夜间提高含车图的采样率。先各做一次相同步数的独立对照，避免把数据分布收益归给新网络。

## 2　从清单保留的六篇

|顺序|论文及证据|迁移到 AWOD 的具体取舍|
|---|---|---|
|1　夜间主试|[YOLA 原文 §3、表 1](https://arxiv.org/pdf/2410.18398) 在 ExDark 上将 YOLOv3 的 mAP50 从 71.0 提到 72.7，TOOD 从 72.5 到 75.2。|原始 RGB 输入，检测器前使用光照不变模块 IIM，保留跨颜色比和零均值约束。先查暗像素对数计算是否稳定。模型参数增量小，仍有全分辨率算子，不能恢复已截断细节。数据集、检测器和 AP 口径都与本项目不同。|
|2　雾天数据实验|[HazeFlow 原文式 22–23](https://arxiv.org/pdf/2509.18190) 的 MCBM 用空间变化的雾密度生成非均匀雾。|只借造雾，保留原生部署图。现有[脚本](../scripts/synthesize_fog.py)的深度代理已随空间变化，增量是让消光系数也变化。固定大气光、深度代理、平均透射率和噪声做对照。简化随机场只能称借鉴，原文的复原结果不能推算检测提升。|
|3　雾天第二阶段|[GDIP 原文 §III-C、表 II–III](https://arxiv.org/pdf/2209.14922) 的 Regularizer 从检测器中间特征预测增强结果，对清晰参考计算 L1 + MSE，推理移除。|只在对齐的合成样本上加重建损失，真实雾图只算检测损失。原文用合成退化的 VOC，RTTS 以测试为主。普通 GDIP 和 MGDIP 推理仍有增强开销。无夜间配对真值时暂缓夜间正则版。|
|4　夜间备选|[FeatEnHancer，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Hashmi_FeatEnHancer_Enhancing_Hierarchical_Features_for_Object_Detection_and_Beyond_Under_ICCV_2023_paper.pdf) 用任务损失学习多尺度特征。|若 YOLA 对暗区小目标无益，且验证集显示低对比漏检集中，再独立试。先单独评估，不与 YOLA 叠加。|
|5　雾天结构参考|[MSFFA-YOLO 摘要](https://doi.org/10.1109/TIM.2023.3318671) 用恢复子网配合改进 YOLOv7。|若窄行人在原图验证集确有明显召回缺口，再研究浅层细节融合。直接改 YOLO11n 的 P3 融合属于自研消融，不能称论文复现。摘要中的 accuracy 不能与本项目 AP 横比。|
|6　已有工作对照|[IA-YOLO](https://doi.org/10.1609/aaai.v36i2.20072) 用检测目标学习图像自适应滤波参数。|[第二次汇报](../docs/第二次汇报报告.md)中已计划尝试。若已有可训练实现，保留为自适应滤波对照。仅手动套滤波器不能验证原方法。|

首轮暂缓清单中的 ConvIR、Retinexformer、HVI-CIDNet、Multinex 等独立复原前端。若还需展示视觉效果，可取固定场景做离线对照，同步展示预测框。MS-DAYolo、DA-RAW 的域适应设定与已有真实两类标注的任务不同。FogGuard 可在清晰配对和教师能力确认后替代 GDIP 做对照。以上属于项目取舍，未逐篇核验清单所有年份、引用数和榜单名次。

## 3　雾天数据能否直接用

[辅助集说明](../awod_data/awod-dataset2/README.md)中的 5,949 张 OTS 清晰图没有随附检测框，直接传给现有造雾脚本会因找不到标签而跳过。另有 `legacy417`，每张都找到了同名标签和同编号、同尺寸的清晰图，但只有 **416 个源编号**。

1. 编号 3759 的普通版和 special 版图片 SHA-256 一致，标注分别为 17 和 18 个 car 框。先隔离这两条，人工裁决后最多保留一条。按 48×48 灰度图相关性排序，优先核查 1233、0236、1693 的配准。相关性只用于排查，训练前要把框叠回清晰图核验。
2. 依据旧 classes.txt 和[现有类别定义](../scripts/rtts_to_yolo.py)，旧 0 → 新 1 行人，旧 1/2/3/5/7 → 新 0 车辆，旧 4/6 忽略。原始 417 条按旧标签共 5,060 个车辆框、777 个行人框，直接追加可能加剧类别不平衡。
3. 按源图分组并排除与真实验证、测试集的重复或近重复。配对裁剪、翻转、缩放必须同步。若配对样本关闭 Mosaic，所有对应对照同样关闭。不得把真实雾图当清晰参考，不把未标注 OTS 当背景图。

## 4　最小实验顺序和停止条件

先用同一折的 **val** 做开发，复用相同版本的原图权重评估。按数据清单核实实际路径。历史五折数字来自 test，不能充当新实验的 val 对照。若训练环境或超参数变动，重跑匹配的原图基线。保持 YOLO11n 初始化、640、batch 16、seed 0、学习率及增强策略一致，新增数据用固定步数替换部分采样，记录真实和合成比例。

|步骤|只改变什么|决定下一步的证据|
|---|---|---|
|诊断|复用已有权重，固定 640 输入验证|同类一对一匹配，固定置信度和 NMS，分别报 IoU 0.5 和 0.75 的召回。按原图 640 口径固定宽度分组。夜间用原图框内亮区比例分组，阈值由训练集确定，增强前后用同一组。|
|夜 N0 → N1|原图 → 原图 + YOLA，先不叠加 MSRCR 或重采样|先看车辆 AP50–95 和高亮组召回，核对行人 AP、误检和整体 mAP50–95。若只在非高亮组改善，不能宣称解决眩光。|
|雾 F0 → F1|真实雾 → 固定比例混入核验过的 OTS 常数 β 合成雾|衡量混入辅助数据的净效果。若行人掉点，先检查框和采样。|
|雾 F1 → F2|同一批源图、同一采样比，仅改为空间 β|F2 胜 F1 才支持非均匀造雾有增益，F2 还需胜 F0 才值得采用。|
|雾 F2 → F3|仅给配对样本加 GDIP 正则分支|先看重建损失与检测损失量级。导出后复查移除分支前后的检测输出。|

**建议的算力分配规则**：先做夜 N1 和雾天诊断。若窄框是主要问题，先试含行人图重采样，再决定是否启动 F1。开发折整体与弱类 AP50–95 均升、另一类无明显下降时，再用另一折 val 复核。方向反复时先换种子复验。锁定方案后跑完整分组五折，报告每折相对原图的差值、均值和波动。既往 test 已反复查看，最后的五折比较仍属内部验证。

## 5　SciSpace 阅读索引

- Hong 等，2024，[You Only Look Around: Learning Illumination Invariant Feature for Low-light Object Detection](https://scispace.com/papers/you-only-look-around-learning-illumination-invariant-feature-1mj8nime9nze)
- Shin 等，2025，[HazeFlow: Revisit Haze Physical Model as ODE and Non-Homogeneous Haze Generation for Real-World Dehazing](https://scispace.com/papers/hazeflow-revisit-haze-physical-model-as-ode-and-non-pbsgv3oau6eh)
- Kalwar 等，2023，[GDIP: Gated Differentiable Image Processing for Object Detection in Adverse Conditions](https://scispace.com/papers/gdip-gated-differentiable-image-processing-for-object-2z358g7j)
- Hashmi 等，2023，[FeatEnHancer: Enhancing Hierarchical Features for Object Detection and Beyond Under Low-Light Vision](https://scispace.com/papers/featenhancer-enhancing-hierarchical-features-for-object-4xlantepf2)
- Zhang 等，2023，[MSFFA-YOLO Network: Multiclass Object Detection for Traffic Investigations in Foggy Weather](https://scispace.com/papers/msffa-yolo-network-multiclass-object-detection-for-traffic-12zloxygl6)
- Liu 等，2022，[Image-Adaptive YOLO for Object Detection in Adverse Weather Conditions](https://scispace.com/papers/image-adaptive-yolo-for-object-detection-in-adverse-weather-zo94vi6m)
