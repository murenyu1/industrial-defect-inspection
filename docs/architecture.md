# 系统架构

## 总览

```
┌──────────────────────── 前端（Vue3 + Element Plus，浏览器）────────────────────────┐
│ 检测工作台 │ 异常分析 │ 伪标注审核 │ 报告与历史 │ 统计看板                              │
│ Canvas 叠加：检测框 + 异常热力图；WebSocket 批量进度；ECharts 看板                    │
└──────────────────────────────────┬──────────────────────────────────────────────────┘
                                   │ REST / WebSocket（契约见 api-contract.yaml）
┌──────────────────────────────────▼──────────────────────────────────────────────────┐
│ 后端 FastAPI（CPU）                                                                  │
│  api/routes ── 只做参数校验与编排                                                    │
│  services/                                                                           │
│   ├─ detection/  YOLOv8n.onnx / YOLOv11n.onnx（onnxruntime）→ 框/类别/置信度          │
│   ├─ anomaly/    EfficientAD（CPU）→ 异常分数 + 像素热力图                            │
│   ├─ weak/       CLIP 零样本分类 + Grad-CAM 定位 + MobileSAM 掩码 → 伪标注候选        │
│   └─ vlm/        火山方舟 VLM（OpenAI 兼容 API）→ 缺陷描述/等级/建议（失败可降级）      │
│  编排层：融合路由（见下）                                                             │
│  tasks/  Celery + Redis：批量检测异步任务；db/ SQLite：历史记录与报告元数据           │
└──────────────────────────────────────────────────────────────────────────────────────┘
   训练侧（不在部署链路）：Kaggle/Colab Notebook → ONNX + meta.json → models/（共享存储）
```

## 融合路由（核心创新点）

1. 图像进入 detection 服务：
   - YOLO 最高置信度 ≥ 阈值（默认 0.45）→ 判定**已知缺陷**，输出框与类别；
   - 无检测或最高置信度 < 阈值 → 进入 anomaly 服务复核。
2. anomaly 服务异常分数 ≥ 阈值但 YOLO 无结果 → 判定**疑似未知缺陷**：
   - 前端提示"未见缺陷类型，建议审核"；
   - 自动进入 weak 伪标注管线（Grad-CAM 热点 → 候选框 → MobileSAM 掩码）；
   - 人工在"伪标注审核"页确认/修改/驳回 → 通过的样本写入 `data/processed/` 回灌下轮训练。
3. 结构化结果（框 + 热力图 + 异常分）汇总后调用 vlm 服务：
   - 生成自然语言：缺陷描述、严重等级（轻微/中等/严重）、处置建议；
   - VLM 超时/失败 → 返回结构化结果并标记"报告生成失败"，不阻断主流程。

## 关键决策记录

- **推理只依赖 ONNX / onnxruntime CPU**：训练框架不进部署链路，环境小、可复现。
- **EfficientAD 而非 PatchCore**：无 GPU 部署，PatchCore memory bank 在 CPU 上慢且吃内存；EfficientAD 轻量、CPU 单张毫秒~几十毫秒级，MVTec 指标接近。
- **MobileSAM 而非原版 SAM**：CPU 上秒级出掩码，满足伪标注审核场景。
- **VLM 走云端 API（火山方舟 Ark）**：本地无 GPU，视觉大模型无法流畅运行；Ark 提供 OpenAI 兼容接口（/chat/completions + image_url），coding plan 可直接调用。
- **YOLO 四人四版**：YOLOv8n（A）、YOLO11n（B）为部署检测器；YOLOv10n（C）仅作 MVTec 有监督上限基线，用于对比无监督方案的标注成本，不部署；YOLOv5n（D）仅用伪标注训练，是弱监督闭环的验收对照，不部署。