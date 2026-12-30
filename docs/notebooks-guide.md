# 云端训练 Notebook 规范与任务清单

## 平台

- **首选 Kaggle Notebook**：每周 30h T4，额度稳定；NEU-DET、MVTec AD 在 Kaggle 有镜像数据集，可直接挂载；权重产物存为 Kaggle Dataset 做版本化共享。
- 备选 Colab（免费版可能断连，仅用于短任务）。
- 本地机器**不训练**，只做 ONNX 推理与系统开发。

## 通用纪律

1. 每个 Notebook 顶部 Markdown 写明：**owner / 数据集及版本 / 输入 / 输出产物 / 预计 GPU 时长 / 复现步骤**。
2. Notebook 只做两件事：**训练** 与 **导出 ONNX + meta.json**；不写后端业务逻辑。
3. 先小规模（10% 数据、5 epoch）跑通全链路，再用剩余 GPU 时长正式训练。
4. 每个 epoch 存 checkpoint 到挂载存储，防断连。
5. 导出 ONNX 后必须在 Notebook 末尾用 onnxruntime 做一次 CPU 推理自检（打印输出形状）。
6. 下载到本地 `models/` 后，跑 `scripts/` 的 ONNX 校验脚本，登记 sha256 到 `models/README.md`。
7. Notebook 定稿后导出 `.ipynb` 提交到本仓库 `notebooks/`（清除输出单元，避免大 diff）。

## 任务清单

| Notebook | Owner | 输入 | 产物 | 预计 T4 时长 |
|---|---|---|---|---|
| `train_yolov8n_neudet.ipynb` | A | NEU-DET（COCO 格式） | `yolov8n_neudet_v1.onnx` + meta.json | ~0.5h（100 epoch） |
| `train_yolov11n_neudet.ipynb` | B | 同上，**同划分同增强** | `yolov11n_neudet_v1.onnx` + meta.json | ~0.5h |
| `train_efficientad_mvtec.ipynb` | C | MVTec AD 2~3 类，仅 train/good | 每类一个 ONNX + meta.json | 每类 ~0.5h |
| `train_yolov10n_mvtec.ipynb` | C | MVTec bottle，掩码转框；测试集固定种子 50/50 划分供监督基线 | `yolov10n_mvtec-bottle_v1.onnx` + meta.json | ~0.3h |
| `weak_pseudo_label_demo.ipynb` | D | NEU-DET 图像级标签 | 无权重（Grad-CAM/MobileSAM 用开源权重）；验证伪标注流程 | CPU 即可，~0.2h GPU 可选 |
| `train_yolov5n_pseudo_neudet.ipynb` | D | NEU-DET 图像级标签 → 伪标注（人工审核后） | `yolov5n_neudet-weak_v1.onnx` + meta.json | ~0.4h |

## 双 YOLO 对比实验要求（A/B 共同遵守）

- 完全相同的数据划分、增强、输入尺寸、epoch、评估脚本；
- 对比表：mAP50、mAP50-95、各类别 AP、参数量、ONNX 大小、**CPU 单张推理耗时**；
- 实验记录放 `reports/experiments/`，结论写入课程报告。

## EfficientAD 评估要求（C）

- 指标：图像级 AUROC、像素级 AUROC、PRO；
- 输出样例：正常图与缺陷图各 3 张的热力图叠加图，存 `reports/experiments/`。

## C 的监督基线对比要求（YOLOv10n）

- 在 MVTec bottle 上做单类（defect）检测，框由 ground_truth 像素掩码转换；
- MVTec 训练集只有正常图，监督基线从测试集按**固定种子 50/50** 划分训练/评估，报告中必须注明此划分；
- 对比论点：EfficientAD 只需正常样本（零缺陷标注），YOLOv10n 需要缺陷框标注——对比 mAP、标注成本、CPU 耗时。

## D 的弱监督训练对比要求（YOLOv5n）

- 用 Grad-CAM + MobileSAM 生成伪框，经"伪标注审核"流程人工确认后训练 YOLOv5n；
- 与 A 的全监督 YOLOv8n 在**同一测试集**上对比 mAP50，量化弱标注恢复的检测性能；
- 时间允许做消融：不同人工修正比例（0% / 50% / 100%）下的 mAP 曲线。

## Kaggle 平台踩坑与离线环境（2026-09-05 实测，全员必读）

1. **GPU/Internet 权限必须先做手机验证**：Kaggle 账号未做 Phone Verification 时，
   Notebook 即使设置 GPU T4 / Internet On，也会被**静默降级**为 CPU 镜像
   （`torch.cuda.is_available() == False`，pip 解析 DNS 失败）。
   验证入口：https://www.kaggle.com/settings → Phone Verification。
   判断方法：跑一个 30 秒诊断内核打印 `torch.cuda.is_available()`。
2. **Internet 不可用时用离线数据集**：已发布私有数据集
   `zephyerovo/ultralytics-bundle-flat`（扁平结构：whl 与权重均在根目录，无 zip 打包，挂载可靠；内含 ultralytics、
   ultralytics-thop、py-cpuinfo、onnx、onnxruntime（linux/py3.12 wheel）与 yolo11n.pt）。
   Notebook 中 Add Input 挂载后离线安装：
   `pip install --no-deps --no-index --find-links=/kaggle/input/ultralytics-offline-bundle/wheels ...`
   yolo11n.pt 与 yolov8n.pt 均已在包内。
3. **API 推送**：`kaggle kernels push -p <dir>`，kernel-metadata.json 中
   `enable_gpu=true`、`dataset_sources` 同时挂载 NEU-DET（`zy12345/neudet`）与离线包；
   状态轮询 `kaggle kernels status <user>/<slug>`；产物 `kaggle kernels output`。
4. Windows 下 `kaggle datasets create` 需在数据集目录内执行（`-p .`），
   目录上传加 `--dir-mode zip`，否则临时文件路径报错。
5. 网页端可手动 Stop 正在运行的内核（CLI 无停止命令）。
6. **避免 --dir-mode zip 打包文件夹**：zip 数据集版本在 Notebook 中可能挂载为空目录；
   所有文件平铺在数据集根目录上传最可靠（2026-09-05 实测）。
7. **P100 兼容垫片已内置** Notebook：检测到 Tesla P100(sm_60) 自动降级安装 torch==2.5.1+cu121。

## EfficientAD（C）Kaggle 实测要点（2026-09-05，本地 CPU 全链路已验证）

- **依赖**：`pip install "anomalib==2.6.0" onnx onnxruntime`（需 Internet）。anomalib 基础包不锁 torch，
  不会动 Kaggle 自带 torch；P100(sm_60) 仍需先垫片 `torch==2.5.1+cu121`（notebook 已内置检测）。
- **数据**：挂载 `ipythonx/mvtec-ad`，用 `anomalib.data.MVTecAD(root=<挂载根>, category="bottle",
  train_batch_size=1, ...)`；数据模块自动处理 `train/good`、`test/good`、`test/<缺陷类>` 与
  `ground_truth` 掩码，无需手动划分。
- **EfficientAD 硬性要求**：`train_batch_size 必须为 1`；预处理**只 Resize 到 256，不含 Normalize**
  （通道归一化在模型 forward 内部用教师网络统计量完成）。
- **训练会自动联网下载两个外部资源**（首次）：ImageNette 自然图（~1.5GB，student-teacher 训练用 OOD
  样本）与 EfficientAD 预训练 teacher 权重（GitHub release）。notebook 把 ImageNette 放到
  `/kaggle/tmp/imagenette`（不打包进输出）。
- **导出**：`engine.export(model, export_type="onnx", export_root=..., model_file_name=...,
  input_size=(256,256))`，产物在 `<export_root>/weights/onnx/<name>.onnx`（注意多一层 `weights/onnx/`）。
  导出阶段需要 `onnx` 包（否则报 `ModuleNotFoundError: No module named 'onnx'`，trace 其实已成功）。
- **ONNX 推理契约**（后端 `backend/app/services/anomaly/__init__.py` 已按此校准）：
  - 输入 `input`：`[N,3,256,256]` RGB float32 **[0,1]**；后端只做 `RGB→resize256→/255`，**勿做 ImageNet 均值减法**；
  - 输出 `pred_score`(图级 float[0,1]，**>0.5 异常**)、`pred_label`(bool)、
    `anomaly_map`(像素热力图 float[0,1]，**>0.5 为异常像素**，256×256)、`pred_mask`(bool)；
  - anomalib 的 post-processor 把分数归一化到 [0,1]，**0.5 即模型学到的阈值**，因此后端**不要再做 min-max**；
    热力图展示以 0.5 为阈值零点、0.8 为固定饱和点，按黄→橙→红渐变叠加，正常区域不上色；不做逐图 min-max。
- **指标**：`engine.test()` 返回 `image_AUROC / image_F1Score / pixel_AUROC / pixel_F1Score`
  （MVTec 带掩码故像素指标齐全；anomalib 2.6 默认评估器不含 PRO/AUPRO，可不报）。

## EfficientAD（C）Kaggle 二次踩坑（v3 定稿，2026-09-05）

- **numpy 不要升到 2.1+**：`pip install anomalib` 默认会把 numpy 升到 2.5.x，与 Kaggle 预装
  numba 0.60（要求 numpy<2.1）冲突，且升级后 numpy 纯 Python 文件与编译 umath 不一致，
  `import torchmetrics` 直接崩（`cannot import name '_center' from 'numpy._core.umath'`）。
  解法：安装命令带约束 `pip install "anomalib==2.6.0" onnx onnxruntime "numpy<2.1"`，
  让 pip 保留 Kaggle 自带 numpy（实测为 2.0.2）。
- **无头环境必须关 rich 进度条**：Kaggle 用 papermill 无界面跑 notebook，Lightning 的 rich
  进度条会用 Live 把 `sys.stderr` 替换为 FileProxy，与 EfficientAd 训练时的 tqdm 相互 flush，
  在 `on_train_start` 触发 `RecursionError: maximum recursion depth exceeded`（还会吞掉真正的异常）。
  解法：`Engine(enable_progress_bar=False, enable_model_summary=False)`。
- 定稿耗时参考：P100 上 bottle（209 张正常样本，30 epoch，batch=1）含 ImageNette/teacher 权重下载，
  全流程约 25–30 分钟；Kaggle 云 CPU 自检 710ms/张（受共享负载影响），本地同机实测 186ms/张。
