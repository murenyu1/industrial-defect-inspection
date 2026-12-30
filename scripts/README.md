# scripts/ — 脚本目录

存放数据转换、权重校验等可复用脚本（一次性探索脚本不放这里，用完即删）。

规划清单：

| 脚本 | Owner | 用途 |
|---|---|---|
| `convert_neudet_to_coco.py` | A/B | NEU-DET 标注转 COCO det 格式，固定种子划分 train/val/test |
| `validate_onnx.py` | A | 检查 ONNX 输入输出形状、CPU 单张推理耗时基线 |
| `sha256sum.py` | 全员 | 权重/数据校验值登记 |
| `prepare_mvtec.py` | C | MVTec 类别子集整理与目录校验 |

脚本须可命令行运行、有 `--help`，不硬编码绝对路径。