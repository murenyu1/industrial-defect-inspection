# notebooks/ — 训练 Notebook

训练只在 Kaggle/Colab 进行；定稿后导出 .ipynb（**清除输出单元**）存放于此作为可复现记录。

| Notebook | Owner | 状态 |
|---|---|---|
| `train_yolov8n_neudet.ipynb` | A | ✅ 完成（mAP50 0.770，权重已入 models/） |
| `train_yolov11n_neudet.ipynb` | B | ✅ 完成（mAP50 0.757，权重已入 models/） |
| `train_efficientad_mvtec.ipynb` | C | ✅ 完成（image_AUROC 1.0 / pixel_AUROC 0.976，权重已入 models/） |
| `train_yolov10n_mvtec.ipynb`（监督基线对比） | C | ✅ 完成（mAP50 0.43，仅实验对比） |
| `weak_pseudo_label_demo.ipynb` | D | ✅ 完成（CLIP 零样本 0.158 / ResNet18 图级 1.0 / Grad-CAM 定位 0.758，1260 张全出伪框） |
| `train_yolov5n_pseudo_neudet.ipynb`（伪标注弱监督训练） | D | ✅ 完成（**弱监督 mAP50 0.140** vs 全监督 YOLOv8n 0.770；ONNX 已入 models/，根因=伪框 IoU 0.32，见 D 报告 §4.1） |
| `train_yolov5n_pseudo_tight_d.ipynb`（v2 收紧消融） | D | ✅ 完成（Grad-CAM 阈值调优+MobileSAM 收紧，mAP50 **0.147** 仅 +0.7 → 纯图级弱监督收敛~0.15，见报告 §4.2） |

规范见 `docs/notebooks-guide.md`；D 的弱监督两步在 Kaggle 的具体操作见 [`docs/runbook-weak-kaggle.md`](../docs/runbook-weak-kaggle.md)。

> 注：D 的**在线 VLM 弱监督闭环**（qwen3-vl 出候选框 + 人工审核回灌 + 容错解析）已在后端本地完成并测试，见 `reports/experiments/2026-09-06_d_weak-vlm-pseudo.md`；上表两个 notebook 是**离线批量伪标注 + YOLOv5n 弱监督 mAP 对比**，需 GPU 跑数。




