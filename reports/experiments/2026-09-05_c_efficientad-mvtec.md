# 无监督异常检测实验：EfficientAD-S on MVTec AD（bottle）

- 日期：2026-09-05
- Owner：C 廖泽楷
- Notebook：`notebooks/train_efficientad_mvtec.ipynb`（[Kaggle kernel](https://www.kaggle.com/code/zephyerovo/efficientad-mvtec-c)）
- 权重：`models/efficientad_mvtec-bottle_v1.onnx`（32.3 MB，sha256 `cb33fa24…a93e6b`）
- 方法：**EfficientAD-S**（student-teacher 知识蒸馏 + 自动编码器，anomalib 2.6.0），**无监督 / 单类（one-class）**
- 数据：MVTec AD - bottle，训练**仅用 `train/good` 正常样本（209 张，零缺陷标注）**，测试集含正常 good 与 broken_large / broken_small / contamination 缺陷及像素掩码
- 训练：image_size=256，epochs=30，train_batch_size=1（EfficientAD 硬性要求），seed=42
- 硬件：Kaggle GPU（Tesla P100，经 torch 2.5.1+cu121 兼容垫片）；推理耗时本地 CPU 实测

## 结果（engine.test 指标）

| 指标 | 数值 | 含义 |
|---|---|---|
| **image_AUROC** | **1.000** | 图级“有无缺陷”二分类 ROC-AUC（满分） |
| image_F1Score | **0.992** | 图级判定 F1 |
| **pixel_AUROC** | **0.976** | 像素级缺陷分割 ROC-AUC（定位能力） |
| pixel_F1Score | 0.777 | 像素掩码 F1（阈值敏感，AUROC 更能反映定位质量） |
| 本地 CPU 推理 | **186 ms/张** | `scripts/validate_onnx.py` 同机 20 次均值（256×256） |
| ONNX 大小 | 32.3 MB | 含教师/学生/自编码器 |

> anomalib 2.6 默认评估器不输出 PRO/AUPRO，本次以 image/pixel AUROC + F1 为准。

## 与全监督路线的定位差异（C 的核心论点）

- **零缺陷标注**：EfficientAD 只用正常样本即可学出像素级缺陷热力图，不依赖缺陷框/掩码标注；
  适合缺陷样本稀少、缺陷类型未知或开集的工业质检场景。
- A/B/D 的 YOLO 路线是全监督/弱监督，必须有缺陷框标注才能训练，且只能检出见过的类别。
- 代价：EfficientAD 单类建模（一个类别一个模型），CPU 耗时（186ms）高于 YOLO（~25ms），
  但给出**像素级定位热力图**而非框，且无需为新缺陷重新标注。
- YOLOv10n 全监督基线（MVTec bottle，mask→框，seed=50 固定 50/50 划分）结果见下表，
  量化“零标注无监督 vs 有标注全监督”的取舍。

## 对照：YOLOv10n 全监督基线（仅实验，Notebook `train_yolov10n_mvtec.ipynb`，[Kaggle](https://www.kaggle.com/code/zephyerovo/yolov10n-mvtec-baseline-c)）

MVTec 的 `train/` 只有正常图，全监督检测器无缺陷可学，只能从 `test/`（good + 3 类缺陷共 83 张）
按 seed=50 固定 50/50 分层划分 train 41 / val 42，缺陷框由 ground_truth 像素掩码转外接矩形。

| 指标 | EfficientAD 无监督 | YOLOv10n 全监督基线 |
|---|---|---|
| 缺陷标注需求 | **0（仅 209 张正常样本）** | 需要缺陷框（本例可用仅 ~31 张缺陷训练图） |
| 图级指标 | **image_AUROC 1.000 / F1 0.992** | mAP50 **0.430** / mAP50-95 0.222 |
| 定位形式 | **像素级热力图**（pixel_AUROC 0.976） | 矩形框（单类 defect） |
| 未知/新缺陷 | 可检出（学到的是“正常”分布） | 只能检出见过的 defect 类 |
| 参数量 / ONNX | 8.1M / 32.3 MB | 2.71M / 9.2 MB |
| 本地 CPU 推理 | 186 ms/张 | **14.2 ms/张** |

**结论**：
1. 在缺陷标注极度稀缺的 MVTec 单类场景，无监督 EfficientAD 图级/像素级指标全面占优（1.0 / 0.976），
   且能给像素热力图、可检出未见过的异常类型；
2. YOLOv10n 受限于极少缺陷标注（mAP50 0.43），但模型小、CPU 快（14ms），
   且随标注增多有提升空间、输出可直接计数的框；
3. 工程上二者互补：**EfficientAD 做“无标注兜底 + 像素定位/未知异常预警”，YOLO 做“已知缺陷的快速计数/分类”**。

> 踩坑：MVTec 各缺陷类与 good 目录下文件名都叫 000.png/001.png…，拍平到训练目录会**跨类同名覆盖**
> （首版因此只训了 ~27 张、mAP50 0.098）；修复为加类别前缀（`broken_large_000.png`）后 41/42 张完整，mAP50 0.43。

## ONNX 推理契约（后端已按此校准）

- 输入 `input`：`[N,3,256,256]`，RGB、float32、**[0,1]**；图内已内置 Resize(256) 与通道归一化，
  后端**只做 RGB→resize256→/255，不再做 ImageNet 均值减法**。
- 输出：`pred_score`（图级 float[0,1]，**>0.5 判异常**）、`pred_label`(bool)、
  `anomaly_map`（像素热力图 float[0,1]，**>0.5 为异常像素**，256×256）、`pred_mask`(bool)。
- 异常分经 anomalib post-processor 归一化，**0.5 即模型学到的阈值**，后端不再做 min-max；
  热力图展示以 0.5 为阈值零点、0.8 为固定饱和点，按黄→橙→红渐变叠加，正常区域不上色；不做逐图 min-max。
- 后端实现：`backend/app/services/anomaly/__init__.py`（按名取输出、会话缓存、mock 降级）；
  `/api/anomaly` 与融合路由默认 category=`bottle`，权重放入后 `/api/health` 的 `efficientad` 自动为 true。

## Kaggle 踩坑（已在 docs/notebooks-guide.md 记录）

1. **numpy 版本冲突**：`pip install anomalib` 默认把 numpy 升到 2.5.2，与 Kaggle 预装 numba 0.60（要求 numpy<2.1）
   冲突且 numpy 自身文件不一致，`torchmetrics` import 即崩（`cannot import name '_center'`）。
   解法：安装时加 `"numpy<2.1"` 约束，让 pip 保留 Kaggle 自带 numpy。
2. **rich 递归死循环**：无头 papermill 环境下 Lightning rich 进度条用 Live 把 `sys.stderr` 包成 FileProxy，
   与 EfficientAd 训练时的 tqdm 相互 flush，触发 `RecursionError`（会吞掉真实异常）。
   解法：`Engine(enable_progress_bar=False, enable_model_summary=False)`。
3. **导出依赖**：anomalib 导出 ONNX 需要 `onnx` 包（否则报 `No module named 'onnx'`，但 trace 其实已成功）；
   产物在 `<export_root>/weights/onnx/<name>.onnx`（多一层 `weights/onnx/`）。
4. 训练首次会自动联网下载 ImageNette（~1.5GB OOD 自然图）与 EfficientAD 预训练 teacher 权重（GitHub release），
   均放 `/kaggle/tmp` 避免打包进内核输出。

