# AWOD 的 GDIP 与 YOLO11n 端到端联调交付文档

本文档面向组内成员与训练机操作人员，完整说明 **GDIP（Gated Differentiable Image Processing）+ YOLO11n 端到端联合训练** 的架构设计、环境准备、标准运行命令、消融开关、产物验收与推理集成方式。

---

## 一、模型架构与核心文件分工

### 1. 数据流与联调原理

[GDIP 参考实现](https://github.com/Gatedip/GDIP-Yolo) 的七个并行可微图像滤波分支在本项目由 [GatedDIP](../core/dehaze/gdip.py) 实现。联合模型 [GDIPDetectionModel](../core/dehaze/gdip_yolo.py) 继承 Ultralytics 的 `DetectionModel`，保留原始 `model.*` 权重名，新增 `gdip.*`。首次构造时先让 YOLO 通过虚拟前向确定步幅，然后挂载 GDIP。

```text
原始雾/夜 RGB 图像 → Ultralytics 数据增强、缩放和填边 → [0, 1] BCHW
    → GDIP (强制 FP32 计算与权重) → 恢复输入 dtype → YOLO11n → 原生检测损失 (box + cls + dfl)
          │                                                           │
          └─ 七维门控 last_gates（仅记录时 detach）                     └─ 梯度反向传播同时更新 GDIP 与 YOLO11n
```

- **弱监督端到端学习**：不依赖成对清晰原图，没有额外像素重建损失，直接由 YOLO 检测框损失驱动 GDIP 学习“因图制宜”的增强参数与门控权重。
- **七维门控顺序**：`wb`、`gamma`、`identity`、`sharpening`、`defog`、`contrast`、`tone`（各门控独立取值于 `[0.01, 1.0]`，合计不要求为 1）。默认 `identity_init=True` 将初始恒等门控设为约 `0.90`、其余六路约 `0.05`（注：末端逐图 Min-Max 归一化仍可能拉伸低动态范围雾图的对比度）。
- **FP32 数值保护**：主干可使用 AMP；通过父模块执行 `ema.half()` 或半精度切换时，GDIP 参数和浮点缓冲区通过 `_apply` 从原值保留 FP32，同时跟随设备和内存布局，避免 `pow` / 除法半精度溢出。
- **惰性导入隔离**：通过 `core.dehaze` 惰性导入联合模型、训练器和验证器；仅使用 `RetinexBDCP` 等离线算法时不会加载 `torch` 或 `ultralytics`。

### 2. 核心文件一览

| 文件 | 职责 |
| --- | --- |
| [core/dehaze/gdip.py](../core/dehaze/gdip.py) | `GDIPVisionEncoder`、`GatedDIP`（7 分支可微滤波 + FP32 保护）与 `GDIPDehazer`（NumPy 推理适配器） |
| [core/dehaze/gdip_yolo.py](../core/dehaze/gdip_yolo.py) | `GDIPDetectionModel`（挂载 GDIP 的 YOLO11n 模型封装 + `export_gdip_checkpoint` 导出） |
| [core/dehaze/gdip_trainer.py](../core/dehaze/gdip_trainer.py) | `GDIPDetectionTrainer`（差分学习率、热身冻结、缓存文件锁、伴随导出）、`GDIPDetectionValidator`（门控采集）与对照组 `FoldDetectionTrainer` |
| [scripts/gdip_evaluation.py](../scripts/gdip_evaluation.py) | 留出 `test` 单次评测、7 维门控柱状预览图 `gdip_preview.jpg` 渲染、五折汇总 CSV/JSON 生成 |
| [scripts/train_gdip_fivefold.py](../scripts/train_gdip_fivefold.py) | **统一命令行入口**：负责清单完整性审计、五折训练、断点续训、防覆盖锁与自动评测汇总 |
| [tests/test_gdip.py](../tests/test_gdip.py) / [tests/test_gdip_yolo.py](../tests/test_gdip_yolo.py) | 单元测试与端到端联调集成测试（纯合成张量，无数据集依赖） |

---

## 二、开跑前准备（训练机必查 Checklist）

1. **拉取最新代码并安装新增依赖**：
   ```bash
   git pull
   pip install -U filelock PyYAML
   ```
2. **准备官方 COCO 预训练权重 `yolo11n.pt`**：
   - 将原版 80 类 COCO `yolo11n.pt` 放在仓库根目录（或运行时通过 `--model /path/to/yolo11n.pt` 指定）。
   - 脚本**故意禁止自动联网下载**，且会校验权重必须是 80 类 COCO `yolo11n.pt`（禁止拿历史某折权重继续训，杜绝数据泄漏）。
3. **在目标训练机上先跑一遍全量单测（约 10~20 秒）**：
   ```bash
   python -m unittest discover -s tests -v
   ```
   确保当前环境的 PyTorch / Ultralytics 版本（如训练机 `8.4.216` 或本机 `8.4.138`）全部 `OK` 后再开训。
4. **数据与环境纪律**：
   - `--data-root` **必须指向原始雾图/夜图五折目录**（脚本会自动拦截含 `dehazed`、`msrcr`、`balanced_dcp` 的离线增强路径）。
   - **同环境对照原则**：历史原图基线（`8.4.175`、`cache=True`、`workers=8`）与本次基线（`8.4.216`、`cache=False`、`workers=4`）的 mAP50 相差约 `0.55 pp`，但两次同时改变了环境/版本和 dataloader 设置，不能把差异单独归因于版本。**GDIP 联调结果必须与同一台训练机、同一软件环境跑出的 `--no-gdip` 原图基线进行逐折配对比较**。
   - **显存参考**：`imgsz=640, batch=16, amp=True` 下，纯 YOLO11n 约占 `3.5–4.2 GB`；GDIP + YOLO11n（因前端 7 分支 FP32 反向激活）约占 `6.2–7.0 GB`。RTX 4090/3090 等大显存卡可轻松 `batch=16`；RTX 4060（8 GB）请关闭其他占显存程序，若 OOM 可降 `--batch 8`（仅建议用于单折探路，正式对比请与对照组保持相同 `batch`）。

---

## 三、全流程标准命令脚本

> 以下所有命令均在**仓库根目录**下执行；Windows PowerShell 中可将行尾续行符 `\` 替换为反引号 `` ` `` 或写成单行。不同实验务必使用**新的 `--output` 目录**。

### Step 1：单折快速冒烟 / Fold 1 探路（雾天）

先跑 Fold 1 验证门控是否正常学习、指标趋势是否正向：

```bash
# 极速冒烟（2 epochs，几分钟验证全链路与产物生成）
python scripts/train_gdip_fivefold.py \
  --data-root awod_data/processed/fog_2cls_clean_v1/folds5_grouped_v1 \
  --output runs/gdip_fog_smoke \
  --folds 1 --epochs 2 --batch 16 --device 0

# Fold 1 正式探路（100 epochs）
python scripts/train_gdip_fivefold.py \
  --data-root awod_data/processed/fog_2cls_clean_v1/folds5_grouped_v1 \
  --output runs/gdip_fog_fold1_v1 \
  --folds 1 --epochs 100 --batch 16 --device 0
```

### Step 2：同环境纯原图五折对照组（`--no-gdip`）

- **雾天同环境原图对照组已完成**：见 `deliverables/fog_2cls_clean_v1_fivefold_20261206/`（Py 3.11.18 + Torch 2.14.1 + Ultralytics 8.4.216）：
  - `Precision`: `0.8765 ± 0.0157` | `Recall`: `0.7303 ± 0.0169`
  - **`mAP50`: `0.8295 ± 0.0174`** | **`mAP50-95`: `0.5476 ± 0.0166`**
  - `vehicle mAP50`: `0.8822 ± 0.0066` | `person mAP50`: `0.7768 ± 0.0289`
- **夜间同环境原图对照组**（若准备在当前训练机跑夜间 GDIP，建议先补跑同环境夜间对照）：
  ```bash
  python scripts/train_gdip_fivefold.py \
    --data-root awod_data/processed/night_2cls_clean_v2/folds5_grouped_v1 \
    --output deliverables/night_2cls_clean_v2_fivefold_ctrl \
    --no-gdip --epochs 100 --batch 16 --device 0
  ```

### Step 3：雾天五折正式联调（直接对比 `fog_2cls_clean_v1_fivefold_20261206`）

```bash
python scripts/train_gdip_fivefold.py \
  --data-root awod_data/processed/fog_2cls_clean_v1/folds5_grouped_v1 \
  --output deliverables/fog_2cls_gdip_v1_fivefold \
  --epochs 100 --batch 16 --device 0
```

### Step 4：夜间五折正式联调（同一脚本，仅切换 `--data-root`）

```bash
python scripts/train_gdip_fivefold.py \
  --data-root awod_data/processed/night_2cls_clean_v2/folds5_grouped_v1 \
  --output deliverables/night_2cls_gdip_v1_fivefold \
  --epochs 100 --batch 16 --device 0
```

### Step 5：中断恢复与多折续跑

脚本内置折级文件锁与 SHA256 摘要校验，默认拒绝覆盖已有目录：

```bash
# 1) 训练中途断电/中断后，从 last.pt 续训（或仅补跑未完成的 test 评测）
python scripts/train_gdip_fivefold.py \
  --data-root awod_data/processed/fog_2cls_clean_v1/folds5_grouped_v1 \
  --output deliverables/fog_2cls_gdip_v1_fivefold \
  --resume --device 0

# 2) 跳过已完成（含 complete.json 且摘要一致）的折，继续补跑剩余折
python scripts/train_gdip_fivefold.py \
  --data-root awod_data/processed/fog_2cls_clean_v1/folds5_grouped_v1 \
  --output deliverables/fog_2cls_gdip_v1_fivefold \
  --skip-existing --device 0
```

> 多卡机器支持在不同终端用不同 `--device` 和 `--folds` 并行跑同一 `--output` 目录（例如卡 0 跑 `--folds 1 2 3`、卡 1 跑 `--folds 4 5`），折目录锁和共享缓存锁会自动保证安全。单折不支持 DDP（`--device` 只能传单卡）。

### Step 6：常用调参 & 消融对比命令（对应论文 Table IV 及工程调优）

| 实验目的 | 在基础命令上追加的参数 | 说明 |
| --- | --- | --- |
| **增大 GDIP 学习率** | `--gdip-lr 5e-4` | 若 `gdip_gates.csv` 门控长期停在 `0.90/0.05` 附近不动时启用 |
| **两阶段热身联调** | `--warmup-gdip-epochs 5` | 前 5 轮冻结 YOLO 参数与 BN 统计，仅训练 GDIP，之后全网联调 |
| **防车灯染蓝（中性大气光）** | `--neutral-airlight` | 强制 Defog 大气光 RGB 中性化，抑制暖黄车灯造成的背景偏蓝 |
| **空间暗通道对照** | `--dark-channel-win 15` | 从官方逐像素暗通道（`1`）切换为 `15×15` 空间最小池化 |
| **Mosaic 消融** | `--mosaic 0.0` 或 `--close-mosaic 30` | 验证减少 4 图拼接对全局天气估计的影响（需同配置跑 `--no-gdip` 对照） |
| **去门控消融 (`GDIP w/o gates`)** | `--no-gates` | 7 分支等权融合，验证动态门控收益 |
| **去分支归一化消融 (`GDIP-unnormalized`)** | `--no-normalize-branches` | 验证分支融合前逐图归一化的必要性 |
| **去恒等初始化消融** | `--no-identity-init` | 验证恒等残差起点对预训练检测器的保护作用 |
| **原论文大编码器对照** | `--encoder-preset paper` | 切换为原论文 `64→1024` 编码器（~6.5M 参数）做容量对照 |

---

## 四、默认超参与实验口径对照表

| 项目 | 默认值与约定 |
| --- | --- |
| **检测协议（与原图基线完全对齐）** | `optimizer=auto`、`mosaic=1.0`、`close_mosaic=10`、`lr0=0.001`、`imgsz=640`、`batch=16`、`epochs=100`、`patience=30`、`seed=0`、`amp=True`。注意 `auto` 会忽略传入的 `lr0`：2 类时原生按 `0.002*5/(4+2)` 解析为 `AdamW(lr0=0.001667)`，基线 `optimizer.json` 记录的 `initial_lr` 也是 `0.001667` |
| **GDIP 差分学习率** | YOLO 主干完全沿用 `auto` 选出的原生优化器与学习率；GDIP 拆出独立参数组，基准学习率 `gdip_lr=1e-4`（权重沿用原组衰减，偏置无衰减，从零热身并随调度衰减；`MuSGD` 下 GDIP 自动关闭 Muon） |
| **GDIP 默认结构** | `encoder_preset=light`（编码器约 278K 参数，含门控/各滤波头共约 284K）、`encoder_input_size=256`、`dark_channel_win=1`、`t0=0.01`、`identity_init=True`、`neutral_airlight=False` |
| **数据集校验口径** | 选择单折也会校验全部 5 折：`0=vehicle`、`1=person`、标签存在性、折内 `train/val/test` 互斥、每张图恰好进入一次 `test` |
| **早停与评测纪律** | 训练期间仅用 `val` 选 `best.pt`；每折训练完成后仅用 `best.pt` 评测一次 `test`，严禁按 `test` 调参 |

---

## 五、输出产物清单与验收标准

### 1. 目录结构（位于 `--output` 下）

```text
<output>/
├── experiment_config.json          # 初始权重 SHA256、五折清单 SHA256、环境版本、全部训练与 GDIP 超参
├── test_summary.json               # 已完成各折的 test 指标 + 跨折 mean/std (ddof=1)/min/max
├── test_summary.csv                # 同上，UTF-8-SIG 编码，可直接用 Excel 打开
├── metrics/
│   ├── foldK.json                  # 第 K 折留出 test 检测指标（Precision/Recall/mAP50/mAP50-95 及分项）
│   └── foldK_gates.json            # 第 K 折 test 集 7 维门控均值与标准差（用于绘制论文 Fig. 6）
├── test/foldK/
│   └── gdip_preview.jpg            # test 顺序首/中/末三张图三联对比（原图 | GDIP | GDIP+YOLO框 + 7维门控条）
└── train/foldK/
    ├── args.yaml                   # Ultralytics 完整训练配置
    ├── optimizer.json              # 实际生效的优化器名称、AMP 状态与各参数组 lr/weight_decay/use_muon
    ├── results.csv                 # 逐轮训练损失、学习率与 val 指标
    ├── gdip_gates.csv              # 逐轮（epoch 从 1 起）val 集 7 维门控均值与总体标准差
    ├── trained.json / complete.json# 训练完成与评测完成的产物 SHA256 校验标记
    └── weights/
        ├── best.pt / last.pt       # 含 GDIP + YOLO11n 的联合权重（正式评测与部署使用）
        └── best_gdip.pt / last_gdip.pt  # 伴随导出的独立 GDIP 权重（含 state_dict、gdip_kwargs、epoch）
```

### 2. 训练完成后的 4 项验收检查

1. **看 `optimizer.json`**：确认 `gdip_weight` / `gdip_bias` 的 `initial_lr` 为 `0.0001` 且 `use_muon: false`。
2. **看 `gdip_gates.csv` 与 `foldK_gates.json`**：确认 7 维门控随训练**成功脱离初始值 `[0.05, ..., 0.90]`** 并随图像差异出现非零标准差（`*_std > 0`）；若 100 轮后仍几乎锁死在初始值，应调大 `--gdip-lr`（如 `5e-4`）或开启 `--warmup-gdip-epochs 5`。
3. **看 `test/foldK/gdip_preview.jpg`**：目视检查增强图无大面积偏蓝/死黑/噪点爆炸，检测框定位自然。
4. **看 `test_summary.json`**：与**同环境原图基线**做逐折配对差值与 95% 置信区间统计（雾天对比 `fog_2cls_clean_v1_fivefold_20261206` 的 `mAP50=0.8295 / mAP50-95=0.5476`），并特别关注 `person mAP50` 与 `Recall` 变化。

---

## 六、训练后模型的推理与集成

### 1. 联合模型直接推理（推荐，与评测口径完全一致）

`AWODPipeline` 会自动识别模型内部是否包含 `gdip`：若是联合权重，自动关闭外置 `HybridDehazer`（显式同时传第二个外置增强器会直接报错防止重复增强）；内部 GDIP 耗时计入 `detect_ms`。

```python
import cv2
from core import AWODPipeline

# 环境中需可导入本项目 core 包；仅加载可信来源权重
pipe = AWODPipeline("deliverables/fog_2cls_gdip_v1_fivefold/train/fold1/weights/best.pt")
bgr = cv2.imread("sample.jpg")
res = pipe.process(bgr)  # 返回 detections、enhanced_img、timing
```

### 2. 独立导出 GDIP 增强图（使用伴随权重 `best_gdip.pt`）

伴随权重内置 `gdip_kwargs`，`GDIPDehazer` 会自动恢复训练时的结构选项并采用 `weights_only=True` 安全加载：

```python
import cv2
from core.dehaze import GDIPDehazer

# NumPy 默认 RGB uint8；OpenCV 读取的 BGR 图像请传 color_order="BGR"
dehazer = GDIPDehazer(
    "deliverables/fog_2cls_gdip_v1_fivefold/train/fold1/weights/best_gdip.pt",
    device="cuda",
    color_order="BGR",
)
enhanced_bgr = dehazer.dehaze(cv2.imread("sample.jpg"))
```

> 注：分离部署时的 `uint8` 往返取整和填边顺序与联合前向存在细微差异，**正式指标评测请始终使用联合权重 `best.pt`**。

---

## 七、常见问题排查（FAQ）

- **`FileNotFoundError: Supply the YOLO11n pretrained .pt file`**：仓库根目录缺少 `yolo11n.pt`（已被 `.gitignore` 忽略），请手动放置或传 `--model /路径/yolo11n.pt`。
- **`ValueError: GDIP requires original images, not an enhanced dataset`**：`--data-root` 误指向了离线去雾/MSRCR 目录，请改为 `fog_2cls_clean_v1/folds5_grouped_v1` 或 `night_2cls_clean_v2/folds5_grouped_v1`。
- **`FileExistsError: Existing unfinished fold` / `Refusing to reuse an unrelated directory`**：输出目录已有旧数据；若是续训请加 `--resume`，若是新实验请更换 `--output` 目录名。
- **训练完如何归档交付到 Git**：确认五折目录内 `test_summary.json`、`test_summary.csv`、`experiment_config.json`、`metrics/`、`test/fold*/gdip_preview.jpg`、`train/fold*/{args.yaml,optimizer.json,results.csv,gdip_gates.csv,weights/best.pt,weights/best_gdip.pt}` 完整，再补充 `ANALYSIS.md` 后 `git add` → `commit` → `push`（`.gitignore` 已放行 `deliverables/` 下的交付结果）。
