from fastapi import APIRouter

from app.core.config import settings
from app.services.anomaly import anomaly_service
from app.services.vlm import vlm_client

router = APIRouter(tags=["health"])


@router.get("/api/health")
def health():
    models_dir = settings.models_dir
    return {
        "status": "ok",
        "models": {
            "yolov8n": (models_dir / "yolov8n_neudet_v1.onnx").exists(),
            "yolov11n": (models_dir / "yolov11n_neudet_v1.onnx").exists(),
            "efficientad": any(models_dir.glob("efficientad_*.onnx")),
            "vlm": vlm_client.configured,
        },
    }