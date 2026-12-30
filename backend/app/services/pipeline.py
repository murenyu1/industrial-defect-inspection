"""融合路由编排层（核心创新点，docs/architecture.md）：

YOLO 高置信 → known_defect
YOLO 无结果/低置信 → 异常模型复核
  异常分高 → unknown_defect（触发弱监督伪标注，进人工审核队列）
  否则    → normal
结构化结果汇总 → VLM 生成报告（失败降级，不阻断）。
"""
import io
import logging
import time
import uuid

from PIL import Image

from app.core.config import settings
from app.schemas.detection import AnomalyResult, DetectionResult, LatencyMs, Route
from app.services import weak
from app.services.anomaly import anomaly_service
from app.services.detection import get_detection_service
from app.services.vlm import vlm_client
from app.services import reports_store

logger = logging.getLogger(__name__)


def run_pipeline(
    image_bytes: bytes,
    filename: str,
    detector: str = "yolov8n",
    enable_anomaly: bool = True,
    enable_vlm: bool = True,
) -> DetectionResult:
    image_id = uuid.uuid4().hex[:12]
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    latency = LatencyMs()

    # 1) 监督检测
    svc = get_detection_service(detector)
    boxes, det_ms = svc.infer(image)
    latency.detection = round(det_ms, 1)
    high_conf = [b for b in boxes if b.confidence >= settings.conf_threshold]
    max_conf = max((b.confidence for b in boxes), default=0.0)

    anomaly_result: AnomalyResult | None = None
    route = Route.NORMAL

    # 2) 融合路由
    if high_conf:
        route = Route.KNOWN_DEFECT
    elif enable_anomaly:
        t0 = time.perf_counter()
        anomaly_result = anomaly_service.analyze(image, category="bottle")
        latency.anomaly = round((time.perf_counter() - t0) * 1000, 1)
        if max_conf < settings.conf_threshold and anomaly_result.is_anomaly:
            route = Route.UNKNOWN_DEFECT
            # 3) 未知缺陷 → 弱监督伪标注（候选进审核队列，阶段 4 落盘）
            if settings.enable_weak_pipeline:
                try:
                    # 自动产候选伪框（保存原图），交人工在“伪标注审核”页确认；
                    # 审核通过前不写 YOLO 标签，避免污染训练集。
                    pid, candidates = weak.generate(image)
                    logger.info("未知缺陷 %s 生成伪标注候选 %d 个，待人工审核", pid, len(candidates))
                except Exception:
                    logger.exception("伪标注管线失败，不阻断主流程")
        else:
            route = Route.NORMAL
    else:
        route = Route.NORMAL

    # 4) VLM 报告
    report = None
    if enable_vlm:
        t0 = time.perf_counter()
        report = vlm_client.generate_report(image, boxes, anomaly_result)
        latency.vlm = round((time.perf_counter() - t0) * 1000, 1)
        reports_store.save(report)

    logger.info("检测完成 image=%s route=%s boxes=%d", image_id, route.value, len(boxes))
    return DetectionResult(
        image_id=image_id,
        route=route,
        boxes=boxes,
        anomaly=anomaly_result,
        report=report,
        latency_ms=latency,
    )

