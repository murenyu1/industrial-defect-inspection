# models/ — 模型权重目录

**权重不进 Git。** 本目录只存放 ONNX 权重与同名 meta.json（本地使用），共享通过 Kaggle Dataset / 网盘。

## 命名规范

`<model>_<dataset>_<version>.onnx` + `<model>_<dataset>_<version>.meta.json`

## 权重登记清单

| 权重文件 | Owner | 下载链接 | sha256 | 指标 | 日期 |
|---|---|---|---|---|---|
| `yolov8n_neudet_v1.onnx` | A | [Kaggle kernel](https://www.kaggle.com/code/zephyerovo/yolov8n-neudet-a) | `82734cc8a2e2cca9c130cdfde45eb5a95a30982c0168b57517e2c4d4c0d5b1d2` | mAP50 0.770 / mAP50-95 0.439；CPU 24.6ms/张 | 2026-09-05 |
| `yolov11n_neudet_v1.onnx` | B | [Kaggle kernel](https://www.kaggle.com/code/zephyerovo/yolo11n-neudet-b) | `453c3dfa75e7ef7c8aaadf5f7fac1cffe9046091438d6f3774f3d935d66f838b` | mAP50 0.757 / mAP50-95 0.419；CPU 24.5ms/张 | 2026-09-05 |
| `efficientad_mvtec-bottle_v1.onnx` | C | [Kaggle kernel](https://www.kaggle.com/code/zephyerovo/efficientad-mvtec-c) | `cb33fa24290c251e757d1608eab58b830061c05c6c9f76dbb4276fd3ffa93e6b` | image_AUROC **1.0** / pixel_AUROC 0.976；无监督(仅正常样本)；CPU 186ms/张 | 2026-09-05 |
| `efficientad_mvtec-hazelnut_v1.onnx` | C | _待填_ | _待填_ | | |
| `efficientad_mvtec-metal_nut_v1.onnx` | C | _待填_ | _待填_ | | |
| `yolov10n_mvtec-bottle_v1.onnx` | C | [Kaggle kernel](https://www.kaggle.com/code/zephyerovo/yolov10n-mvtec-baseline-c) | `15faf048cdcac94ccc75ce5e952e5bccb9767fce87371537b9a2d37632c2743e`（仅实验，不入 models/） | mAP50 0.43 / mAP50-95 0.222（全监督，test seed=50 切 41/42）；CPU 14.2ms/张 | 2026-09-05 |
| `yolov5n_neudet-weak_v1.onnx` | D | [Kaggle kernel](https://www.kaggle.com/code/zephyerovo/yolov5n-pseudo-neudet-d)（伪标签来自 [weak-pseudo-label-d](https://www.kaggle.com/code/zephyerovo/weak-pseudo-label-d)） | `f96269724e9ceb7d43541b1e6d5e23e079f67b752de96940c58a06c4f672da08` | **弱监督** mAP50 **0.140** / mAP50-95 0.064（仅图像级标签自动伪框，零人工画框）；CPU 19.2ms/张 | 2026-09-06 |
| `yolov5n_neudet-weak-tight_v1.onnx` | D（**实验消融**） | [Kaggle kernel](https://www.kaggle.com/code/zephyerovo/yolov5n-pseudo-tight-d) | `e2ed3fc12ab7b05c7cf201ec77f91dff21575e010d8c7fa095907365ea04a45b` | **弱监督收紧版** mAP50 **0.147** / mAP50-95 0.076（Grad-CAM 阈值调优+MobileSAM 收紧；较 v1 0.140 仅 +0.7，证明纯图级标签自动框收敛~0.15）；CPU 24.7ms/张 | 2026-09-06 |

权重放入本目录前必须通过 `scripts/` 的 ONNX 校验脚本。meta.json 字段见 AGENTS.md §4.2。

