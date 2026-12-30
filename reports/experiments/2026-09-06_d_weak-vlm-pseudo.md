# 弱监督伪标注实验：VLM grounding + CLIP/Grad-CAM 自动伪标注 → YOLOv5n（NEU-DET）

- 日期：2026-09-06
- Owner：D 李腾
- 模块：`backend/app/services/weak/`、`backend/app/services/vlm/`、报告导出
- Notebook：
  - `notebooks/weak_pseudo_label_demo.ipynb`（CLIP 零样本基准 → ResNet18 图级分类 → Grad-CAM 定位 → 阈值+形态学伪框；MobileSAM 可选）
  - `notebooks/train_yolov5n_pseudo_neudet.ipynb`（**仅图级标签**生成的伪框训练 YOLOv5n，与全监督同一 test 集对比）
- 大模型：阿里云百炼 **qwen3-vl-flash**（免费视觉模型，OpenAI 兼容 `/chat/completions`，本地 CPU 即可调，无需 GPU）

## 1. 目的

全监督 YOLO（A 的 YOLOv8n，mAP50 0.770）依赖**逐缺陷框标注**，标注贵、且只能检见过的类。
本实验验证弱监督路线：**只用图像级标签（NEU 文件名前缀即类别，零框标注）**，由模型自动产出候选框，
人工快速审核后回灌训练，量化"标注成本大幅下降后检测精度还剩多少"。

两条互补管线：

| 管线 | 位置 | 依赖 | 角色 |
|---|---|---|---|
| **A. 在线 VLM grounding + 人工审核闭环** | 后端服务（本地可跑） | qwen3-vl API，**无 GPU/torch** | 实时给单张图出候选框，审核通过即写 YOLO 标签回灌 |
| **B. 离线批量自动伪标注** | Kaggle notebook（GPU） | CLIP / ResNet18 / Grad-CAM（MobileSAM 可选） | 对 1260 张 train 图批量出伪框，喂 YOLOv5n |

## 2. 管线 A：视觉大模型 grounding 弱监督（本系统实时链路）

流程：上传图 → VLM 直接输出缺陷边界框（归一化 0~999）+ 类别 → 容错解析 → 前端 Canvas 叠框 →
人工**通过 / 修改后通过 / 驳回** → 通过样本写 `data/processed/pseudo_labels/<id>.txt`（YOLO 格式
`cls cx cy w h`）+ 全量审计 `pseudo_review.jsonl` → 回灌 YOLOv5n 训练集。

降级策略（绝不阻断主流程）：VLM 未配置/超时/报错 → 降级确定性 mock 候选框供前端联调；
VLM 判无缺陷 → 返回空候选（不强行造框）。

### 2.1 VLM 输出容错解析（工程加固，实测）

qwen3-vl-flash 出框质量可用，但 JSON 偶发畸形。实测抽样 **12 张（每类 2 张）** 发现三类真实故障，
均已在 `services/weak` 加固并有回归测试（`backend/tests/test_weak.py`）：

| 故障 | 真实返回样例 | 后果（修复前） | 处理 |
|---|---|---|---|
| 弥漫缺陷整图框 | `{"label":"crazing","x1":0,"y1":0,"x2":999,"y2":999}` | 整幅图框进 YOLO 训练是毒药 | 归一化宽高均 ≥0.97 判定未定位，**丢弃** |
| 逗号粘连 / 漏键 | `{"x1":572,90,"y1":164,"x2":638,290}`（漏 y2，逗号当分隔） | `json.loads` 失败，整段丢弃 | 正则按键取值 + 段内余值补角点（y2 取 >y1 的最小余值） |
| 畸形键名 | `{"y2="469}`（等号后多引号） | 正则匹配不到 y2，丢框 | 键值正则容忍 `=`/引号/大小写 |

抽样实测结果：

| 指标 | 数值 |
|---|---|
| 抽样图片数 | 12（NEU-DET 6 类各 2 张） |
| 返回严格合法 JSON | 8 / 12 |
| 畸形 JSON 被**容错解析救回候选框** | **4 / 12**（修复前这 4 次调用全部 0 框） |
| 最终产出可用候选框 | **10 / 12（83%）** |
| 整图框丢弃 | 1 |
| 空候选（VLM 判无缺陷/未定位） | 2 |

> 关键收益：容错解析把"VLM 已定位但 JSON 写坏"的样本救回，候选覆盖率从仅严格 JSON 可用提升到 83%。
> VLM 类别误判（如把 rolled-in_scale 报成 crazing）不由解析器处理，而是交给**人工审核**这道闸门——
> 这正是弱监督"模型出候选、人来兜底"的设计本意。

## 3. 管线 B：CLIP 零样本 + ResNet18/Grad-CAM 批量伪标注（Kaggle）

`notebooks/weak_pseudo_label_demo.ipynb`：

1. **CLIP 零样本基准**：完全不训练，直接用文本提示（"a photo of steel surface with crazing defects" 等）
   做图级分类，给出弱监督下限（预期 ~0.1~0.3，证明纯通用模型不够、需领域适配）；
2. **ResNet18 图级分类**：只用文件名前缀当图级标签（零框标注）训练；
3. **Grad-CAM 定位**：对预测类取类激活图 → 阈值化 + 形态学连通域 → 外接矩形伪框 + 置信度；
4. （可选）**MobileSAM** 在高激活区抠更紧的掩码/框；
5. 产出 `pseudo_labels.zip`（1260 张 train 图 YOLO 伪标签 + `split_manifest.csv`，seed=42，与 A/B 同源划分）。

`notebooks/train_yolov5n_pseudo_neudet.ipynb`：用上述伪标签当 train、test 集用**真值框**评估，
同一 seed=42 test 集，与全监督 YOLOv8n 可直接对比。

## 4. 结果（弱监督 vs 全监督）

已在 Kaggle T4 跑完（kernel [weak-pseudo-label-d](https://www.kaggle.com/code/zephyerovo/weak-pseudo-label-d)、
[yolov5n-pseudo-neudet-d](https://www.kaggle.com/code/zephyerovo/yolov5n-pseudo-neudet-d)，seed=42 同划分）。

**伪标注管线产出（`pseudo_summary.json`）**：CLIP 零样本 val acc **0.158**；ResNet18 图级 val acc
**1.000**；Grad-CAM 定位 proxy 命中率 **0.758**；1260/1260 张 train 图全部出伪框，共 **1503 个伪框**。

| 模型 / 路线 | 缺陷框标注 | 训练数据 | mAP50 | mAP50-95 | 备注 |
|---|---|---|---|---|---|
| YOLOv8n（A，全监督） | **全部人工真值框** | NEU train 真值 | **0.770** | 0.439 | 全监督上限参照 |
| CLIP 零样本（D） | 0（不训练） | — | 图级 acc **0.158** | — | 弱监督下限，通用模型不够 |
| ResNet18+Grad-CAM 伪框 → YOLOv5n（D，弱监督） | **0 人工框（仅图级标签）** | 1260 张自动伪标签 | **0.140** | 0.064 | 同 test 集；ONNX 已入库，CPU 19.2 ms/张 |
| └ v1：原始 Grad-CAM 伪框（thr 0.5） | 0 人工框 | 1260 张 | 0.140 | 0.064 | 伪框 meanIoU 0.317 |
| └ v2：阈值调优 + MobileSAM 收紧伪框 → YOLOv5n | 0 人工框 | 1260 张 | **0.147** | 0.076 | 伪框 meanIoU 仅升到 0.350；CPU 24.7 ms/张 |

### 4.1 为什么弱监督只有 0.14？——根因是框的 IoU，不是分类

把 1260 个伪框与真值框（xml）在 150 张抽样上做配准（每伪框取与真值框的最大 IoU）：

| 指标 | 数值 | 含义 |
|---|---|---|
| 伪框**类别正确率**（与最佳匹配真值框同类） | **99.5%**（182/183） | 分类几乎全对——ResNet18 图级 100% 决定"是哪类缺陷"没问题 |
| 伪框与真值框**平均 IoU** | **0.317** | 框偏松，定位不贴边 |
| 伪框 IoU≥0.3 占比 | 48%（92/190） | — |
| 伪框 **IoU≥0.5 占比** | **19%**（36/190） | mAP50 要求 IoU≥0.5，这一项直接给 mAP50 封顶 |
| 伪框/真值框数量 | 190 / 337 | Grad-CAM 会把邻近缺陷连成一片、漏标细缺陷 |

分类别看，细薄/弥漫缺陷最松：scratches 0.21、inclusion 0.26、rolled-in_scale 0.28；
纹理块状缺陷较紧：pitted_surface 0.42、patches 0.37、crazing 0.36。

**结论**：纯图级标签自动伪框的瓶颈是**定位精度（IoU）而非识别类别**——类别 99.5% 对，但只有 19% 的框
紧到 IoU 0.5，YOLO 学到的框普遍偏大，mAP50 被压到 0.14。这恰恰说明**伪框不能直接拿来训，必须过一道
"收紧 + 人工审核"**：本系统的两条改进正是对症下药——

1. **VLM grounding（管线 A）** 直接回归紧贴缺陷的框（实测能给出贴合划痕的紧框），替代 Grad-CAM 的松散热区；
2. **人工审核闭环** 对候选框做通过/修改/驳回，通过样本才回灌训练集，把 IoU 从 0.3 拉到接近人工框水平。

> 可继续提升的弱监督手段（留作扩展）：把 Grad-CAM 阈值 `CAM_THR` 调高使框更紧、或开启 `USE_SAM=True`
> 用 MobileSAM 把热区收紧成掩码再转框；以及用 VLM 紧框 + 人工审核后的标签再训一轮 YOLOv5n，预期 mAP50 显著回升。

### 4.2 消融：事后"收紧伪框"为什么只到 0.147？——纯图级弱监督的收敛平台

v2 在 T4 上做了**自动收紧消融**（kernel [yolov5n-pseudo-tight-d](https://www.kaggle.com/code/zephyerovo/yolov5n-pseudo-tight-d)）：
在 val(360) 上扫 Grad-CAM 阈值 {0.45,0.55,0.65,0.75} × 连通域策略(all/largest)，并用 **MobileSAM** 以
CAM 框为 box prompt 把框贴到缺陷边缘，按 IoU0.5-F1 自动选最优（`tight_tuning.json`）：

| 伪框方案 | meanIoU | IoU≥0.5 比例(P50) | GT 召回(R50) | 对应 YOLOv5n mAP50 |
|---|---|---|---|---|
| v1 原始 Grad-CAM（thr 0.5） | 0.317 | 0.19 | — | **0.140** |
| v2 最优 CAM（thr 0.45） | 0.332 | 0.164 | 0.071 | — |
| v2 CAM + **MobileSAM 收紧** | **0.350** | **0.194** | 0.084 | **0.147** |

**结论（关键论点）**：阈值调优 + SAM 边界收紧只把伪框 meanIoU 从 0.32 抬到 0.35、mAP50 从 0.140 抬到
**0.147（几乎持平）**。说明对 NEU-DET 这类**纹理弥漫、边界模糊**的钢带缺陷，Grad-CAM 类激活图本身定位
分辨率有限（7×7 特征图上采样），**事后怎么收紧框都突破不了定位下限**——纯图级标签的自动弱监督在检测任务
上收敛在 ~0.15 的平台，距全监督 0.77 有代际差距。

这正好回答了"为什么系统要做人在回路"：

1. **自动弱监督的价值在"冷启动/省标注"**：1260 张图零人工框就能跑出一个粗检测器（0.14~0.15），并保证
   **类别 99.5% 正确**（是哪类缺陷不会错），可用于**图像级初筛/统计**，但不足以直接做框级质检；
2. **要补框级精度，靠 VLM 紧框 + 人工审核**（管线 A）：VLM 直接回归紧贴缺陷的框（不像 CAM 只有模糊热区），
   再由人工审核通过/修改后回灌——这才是把 mAP 从 0.15 推向 0.77 的现实路径；
3. 这也印证了本系统的**融合路由设计**：高置信交给全监督 YOLO，低置信/未知缺陷走"VLM 出候选 + 人审核"
   的弱监督闭环，而非指望纯自动伪标签一步到位。

> 一句话：**分类可以弱监督（99.5% 对），框定位不能只靠弱监督**——检测的框级精度天花板由定位标签质量决定，
> 这是 v1/v2 两次实验给出的诚实结论。

## 5. 复现方式

> Kaggle 逐步操作（挂载/Add Input/下载/校验/回填）见 **[`docs/runbook-weak-kaggle.md`](../../docs/runbook-weak-kaggle.md)**。


- 管线 A（本地，无 GPU）：配好 `.env` 的 `VLM_API_KEY/BASE_URL/MODEL`（百炼 qwen3-vl-flash），
  启动后端 → 前端"伪标注审核"页上传钢带图 → 生成候选框 → 审核，标签落 `data/processed/`。
- 管线 B（Kaggle GPU）：先跑 `weak_pseudo_label_demo.ipynb` 产出 `pseudo_labels.zip`，
  再把它作为 Add Input 跑 `train_yolov5n_pseudo_neudet.ipynb`，导出 `yolov5n_neudet-weak_v1.onnx`，
  回填 `models/README.md` 与本报告 §4。

## 6. 边界与降级测试

`backend/tests/test_weak.py`（22 项全绿）覆盖：空图/损坏图/4000×4000 超大图、未知类别标签归一化、
VLM 未配置走 mock、VLM 异常降级不阻断、VLM 空结果不强行造框、整图框丢弃、畸形 JSON 解析回归、
审核通过写 YOLO 标签/驳回不回灌但留痕、20 并发审核线程安全、审核历史接口。
