from enum import Enum

from pydantic import BaseModel

from app.schemas.common import BBox
from app.schemas.report import Report


class Route(str, Enum):
    """融合路由判定结果（docs/architecture.md）。"""

    KNOWN_DEFECT = "known_defect"      # YOLO 高置信：已知缺陷
    UNKNOWN_DEFECT = "unknown_defect"  # YOLO 无结果但异常分高：疑似未知缺陷
    NORMAL = "normal"                  # 未见异常


class AnomalyResult(BaseModel):
    score: float
    is_anomaly: bool
    heatmap_url: str | None = None


class LatencyMs(BaseModel):
    detection: float = 0.0
    anomaly: float = 0.0
    vlm: float = 0.0


class DetectionResult(BaseModel):
    image_id: str
    route: Route
    boxes: list[BBox] = []
    anomaly: AnomalyResult | None = None
    report: Report | None = None
    latency_ms: LatencyMs = LatencyMs()