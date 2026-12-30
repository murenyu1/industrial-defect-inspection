# 数据集规范

## 选用数据集

| 用途 | 数据集 | 规模 | Owner | 备注 |
|---|---|---|---|---|
| 监督检测 | NEU-DET（钢带表面缺陷） | ~1800 张，6 类（crazing/inclusion/patches/pitted_surface/rolled-in_scale/scratches），带框 | A/B | Kaggle 有镜像，Notebook 直接挂载 |
| 无监督异常 | MVTec AD（选 2~3 类：bottle、hazelnut、metal_nut） | 每类训练集 200~300 张正常图 + 测试集含缺陷 | C | 像素级 GT，指标与论文可比 |
| 弱监督/零样本 | 复用上述数据的图像级标签 | — | D | 仅用"有/无缺陷"图像级标签 |

受免费 GPU 额度限制选取子集，报告中注明并与官方论文同子集对比指标。

## 目录结构（data/ 不进 Git）

```
data/
├── raw/                       # 原始下载，只读，不许修改
│   ├── neu-det/
│   └── mvtec-ad/<category>/
└── processed/                 # 转换后，训练/评估直接使用
    ├── neu-det-coco/
    │   ├── images/{train,val,test}/
    │   └── annotations/{train,val,test}.json   # COCO det 格式
    └── mvtec-ad/<category>/   # 保持 MVTec 原结构：train/good, test/<class>, ground_truth/
```

## 划分与格式约定

- **按产品实例/场景划分 train/val/test（建议 7:2:1），禁止随机划分**，防止同一产品表面跨集泄漏；划分脚本放 `scripts/`，固定随机种子并输出划分清单。
- 检测标注统一 COCO det 格式；类别 id 与名称映射写入权重同名 `.meta.json`。
- 异常检测保持 MVTec 标准结构，训练只使用 `train/good/`。
- C 的 YOLOv10n 监督基线是特例：MVTec 训练集仅含正常图，监督基线在**测试集**上按固定种子 50/50 划分训练/评估，框由 `ground_truth/` 掩码转换；该划分仅用于"标注成本对比"实验，EfficientAD 仍严格只用 `train/good/`，两者评估互不影响。
- 数据增强（Albumentations：亮度/裁剪/噪声/CutMix 缺陷贴片）配置写在 Notebook 中，可复现。
- 数据下载方式、版本、校验值登记在 `data/README.md`。