# 工业表面缺陷智能检测系统（多范式：全监督 + 无监督 + 弱监督/视觉大模型）

面向工业表面缺陷的智能质检系统，在 **CPU、无独立显卡** 的环境下即可运行推理，
把三条主流视觉检测范式融合进同一套 FastAPI + Vue3 系统：

- **全监督目标检测**：YOLOv8n / YOLO11n（NEU-DET 钢带 6 类缺陷，输出框 + 类别 + 置信度）
- **无监督异常检测**：EfficientAD（仅用正常样本训练，输出像素级异常热力图，能发现未知缺陷）
- **弱监督伪标注 + 视觉大模型（VLM）**：CLIP / ResNet18 / Grad-CAM / MobileSAM 自动伪框 + YOLOv5n 弱监督训练；
  qwen3-vl 视觉大模型直接出候选框、写质检报告，人工审核后回灌训练集（人在回路）

> 训练全部在 Kaggle 免费 GPU 完成，本地只加载 ONNX 做 CPU 推理；**模型权重 / 数据集 / API 密钥不在本仓库**（见 [models/README.md](./models/README.md)、[data/README.md](./data/README.md)）。

---

## ✨ 核心结果（seed=42 同划分、同一 test 集，CPU 实测）

| 路线 | 模型 | 缺陷标注 | 核心指标 | CPU |
|---|---|---|---|---|
| 全监督检测 | YOLOv8n | 全部人工框 | **mAP50 0.770** / mAP50-95 0.439 | 24.6 ms |
| 全监督检测 | YOLO11n | 全部人工框 | mAP50 0.757 / mAP50-95 0.419（参数少 14%） | 24.5 ms |
| 无监督异常 | EfficientAD-S | **0**（仅 209 张正常图） | **image AUROC 1.000** / pixel AUROC 0.976 | 186 ms |
| 监督基线对照 | YOLOv10n | 需框（缺陷样本极少） | mAP50 0.430（佐证标注成本影响） | 14.2 ms |
| 弱监督检测 | YOLOv5n v1（Grad-CAM 伪框） | **0 画框**（仅图级标签） | mAP50 0.140 | 19.2 ms |
| 弱监督检测 | YOLOv5n v2（+SAM 收紧） | 0 画框 | mAP50 0.147 | 24.7 ms |
| 大模型伪标注 | qwen3-vl-flash | 0 | 出框可用率 83%（VLM 报告 ~1 s/张，API） | — |

**关键发现**：弱监督伪框**类别正确率 99.5%** 但平均 IoU 仅 0.32（只 19% 达 IoU 0.5），
所以检测框 mAP 被封在 ~0.15 —— “**分类可以弱监督，框定位不能只靠弱监督**”，
这量化论证了“VLM 出紧框 + 人工审核回灌”人在回路闭环的必要性。完整分析见
[训练结果总报告](./reports/2026-09-06_训练结果总报告与分析.md)。

---

## 🏗️ 系统架构

```
                         ┌──────────────────────┐
  待检图像（单张/批量）──▶│  融合路由（pipeline） │
                         └──────────┬───────────┘
        ┌────────────────┬──────────┼───────────────┬────────────────┐
        ▼                ▼          ▼               ▼                ▼
   全监督 YOLO     无监督 EfficientAD   弱监督/VLM          人工审核/回灌
   v8n / v11n      像素热力图/未知缺陷   qwen3-vl 出框+报告   通过→YOLO标签
   mAP50 0.77      AUROC 1.0           伪标注闭环
        └────────────────┴──────────┴───────────────┴────────────────┘
                         ▶  Vue3 前端：检测框 + 热力图 Canvas 叠加 + VLM 报告
后端 FastAPI（ONNX Runtime，CPU）｜ 批量进程内任务队列 ｜ VLM 失败自动降级不阻断
```

---

## 🚀 快速开始

> 现场演示流程见 [docs/demo-guide.md](./docs/demo-guide.md)。

**前置**：Python 3.11、Node.js 18+、联网（调视觉大模型；断网会自动降级）。

```bash
# 1) 后端（创建虚拟环境 + 装 CPU 依赖）
cd backend
python -m venv .venv
# Windows（免激活，绕开 PowerShell 脚本策略）：
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
#   macOS/Linux：.venv/bin/pip install -r requirements.txt

# 2) 配置 .env（项目根目录，复制 .env.example；填入 VLM key，或设 ENABLE_VLM=false 跑离线降级）
copy ..\.env.example ..\.env        # Windows

# 3) 放入模型权重到 models/（权重不进仓库，按 models/README.md 从 Kaggle 链接获取）

# 4) 启动后端（:8000）
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload

# 5) 前端（新终端）
cd ../frontend
npm install          # 慢可用 --registry=https://registry.npmmirror.com
npm run dev          # 打开 http://localhost:5173
```

启动后：API 文档 http://127.0.0.1:8000/docs ；健康检查 `/api/health` 返回各模型是否就绪。

---

## 📁 目录结构

```
├── backend/            FastAPI 后端（CPU 推理）
│   ├── app/api/routes/     路由（detect / anomaly / weak / reports / tasks）
│   ├── app/services/       detection(YOLO) / anomaly(EfficientAD) / weak(伪标注) / vlm(大模型)
│   └── app/schemas/        pydantic 契约模型
├── frontend/           Vue3 + TS + Element Plus（检测/异常/伪标注审核/报告/看板五个页面）
├── notebooks/          Kaggle 训练 Notebook（YOLO×4、EfficientAD、弱监督伪标注）
├── models/             ONNX 权重（不入 Git，README 有下载链接与 sha256）
├── data/               数据集（不入 Git）
├── scripts/            ONNX 校验、sha256、数据格式转换
├── docs/               架构/契约/数据集/训练规范/demo-guide
└── reports/            实验记录与训练结果总报告
```

---

## 📊 训练（Kaggle GPU）

训练 Notebooks 在 [`notebooks/`](./notebooks)，步骤与踩坑见 [docs/notebooks-guide.md](./docs/notebooks-guide.md)
与 [弱监督 Kaggle 手册](./docs/runbook-weak-kaggle.md)。四个成员各用一个不同 YOLO 版本：

| 成员 | 负责 | 模型 |
|---|---|---|
| A | 全监督检测 | YOLOv8n |
| B | 全监督检测 + 前端 | YOLO11n |
| C | 无监督异常 + 监督基线 | EfficientAD / YOLOv10n |
| D | 弱监督 + 视觉大模型 | CLIP/Grad-CAM/MobileSAM / YOLOv5n / qwen3-vl |

---

## 🔑 关于 API 密钥与隐私

- `.env`（含 VLM key）、模型权重、数据集**均已被 .gitignore 排除，不在仓库中**；`.env.example` 仅占位。
- 大模型用 OpenAI 兼容接口（默认阿里云百炼 qwen3-vl-flash），自行在 `.env` 填 key 即可；
  未配置/断网时系统自动降级为结构化结果或 mock 候选框，主流程不阻断。
- 密钥只从环境变量读取，不写进代码、日志或提交。

---

## 📚 文档索引

| 文档 | 内容 |
|---|---|
| [docs/architecture.md](./docs/architecture.md) | 系统架构与多范式推理设计说明 |
| [docs/demo-guide.md](./docs/demo-guide.md) | 系统功能演示流程与兜底预案 |
| [docs/api-contract.yaml](./docs/api-contract.yaml) | 前后端 API 契约（OpenAPI 3.1） |
| [reports/2026-09-06_训练结果总报告与分析.md](./reports/2026-09-06_训练结果总报告与分析.md) | 全模型指标与三范式对比分析 |

## 🧪 验证

- 后端：`cd backend && .\.venv\Scripts\python.exe -m pytest -q`（22 项边界测试）
- 前端：`cd frontend && npm run build`
- 权重：`python scripts/validate_onnx.py models/<name>.onnx`

