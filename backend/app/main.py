import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import anomaly, detect, health, reports, tasks, weak
from app.core.config import settings

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="工业表面缺陷智能检测系统", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev；部署阶段收紧
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=str(settings.upload_path)), name="uploads")

for r in (health, detect, tasks, anomaly, weak, reports):
    app.include_router(r.router)


@app.get("/")
def root():
    return {"name": "defect-inspection-system", "docs": "/docs", "health": "/api/health"}