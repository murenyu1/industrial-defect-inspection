# backend/ — FastAPI 后端（CPU 推理）

## 结构

```
app/
├── main.py              # 应用入口（待建）
├── api/routes/          # 路由层：只做参数校验与编排
├── core/                # 配置（pydantic-settings）、日志、异常
├── schemas/             # pydantic 模型，服务间唯一交互语言
├── services/
│   ├── detection/       # A/B：YOLOv8n / YOLOv11n onnxruntime 推理
│   ├── anomaly/         # C：EfficientAD 推理 + 热力图
│   ├── weak/            # D：CLIP / Grad-CAM / MobileSAM 伪标注
│   └── vlm/             # D：Qwen-VL API 客户端（超时降级）
├── tasks/               # Celery 批量任务
└── db/                  # SQLite 模型与会话
tests/                   # pytest，边界测试见 AGENTS.md §8
```

## 纪律

- 推理只依赖 onnxruntime（CPU）；训练框架不进主依赖。
- 四个服务包互不 import 内部实现，只通过 `schemas/` 交互。
- 配置走环境变量；新增配置先改根目录 `.env.example`。
- 接口以 `docs/api-contract.yaml` 为准。

## 运行（集成阶段补全）

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
celery -A app.tasks worker --loglevel=info   # 另开终端
```