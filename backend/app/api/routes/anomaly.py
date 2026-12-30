import io

import fastapi
from fastapi import APIRouter, File, Form, UploadFile
from PIL import Image

from app.schemas.detection import AnomalyResult
from app.services.anomaly import anomaly_service

router = APIRouter(tags=["anomaly"])


@router.post("/api/anomaly", response_model=AnomalyResult)
async def analyze_anomaly(
    image: UploadFile = File(...),
    category: str = Form("bottle"),
):
    data = await image.read()
    if not data:
        raise fastapi.HTTPException(400, "空图片")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise fastapi.HTTPException(400, "图片无法解析")
    return anomaly_service.analyze(img, category=category)