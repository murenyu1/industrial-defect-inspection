# data/ — 数据集目录

**数据集不进 Git。** `raw/` 为只读原始数据，`processed/` 为转换后数据。

## 数据集获取

| 数据集 | 用途 | 获取方式 | Owner |
|---|---|---|---|
| NEU-DET | 监督检测 | Kaggle 搜索 "NEU-DET" 镜像数据集，Notebook 内挂载；本地下载放 `raw/neu-det/` | A/B |
| MVTec AD（bottle/hazelnut/metal_nut） | 无监督异常 | 官网 https://www.mvtec.com/company/research/datasets/mvtec-ad 下载（需注册），或 Kaggle 镜像 | C |

## 目录结构

见 `docs/dataset.md`。转换脚本统一放 `scripts/`，输出到 `processed/`；划分固定随机种子并保存划分清单。