import fastapi
from fastapi import APIRouter, File, Form, UploadFile

from app.schemas.detection import DetectionResult
from app.services.pipeline import run_pipeline

router = APIRouter(tags=["detect"])


@router.post("/api/detect", response_model=DetectionResult)
async def detect(
    image: UploadFile = File(...),
    detector: str = Form("yolov8n"),
    enable_anomaly: bool = Form(True),
    enable_vlm: bool = Form(True),
    conf_threshold: float = Form(0.45),
):
    if detector not in ("yolov8n", "yolov11n"):
        raise fastapi.HTTPException(400, "detector 仅支持 yolov8n / yolov11n")
    data = await image.read()
    if not data:
        raise fastapi.HTTPException(400, "空图片")
    return run_pipeline(
        data, image.filename or "upload.jpg",
        detector=detector,
        enable_anomaly=enable_anomaly,
        enable_vlm=enable_vlm,
    )