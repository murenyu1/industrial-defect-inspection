"""监督检测服务：YOLOv8n / YOLO11n ONNX 推理（onnxruntime CPU）。

权重缺失时自动降级为 mock 输出，保证前后端联调不被训练进度阻塞。
真实 ONNX 后处理（letterbox + NMS）待 A/B 拿到权重后在各自分支校准，
以权重同名 .meta.json 中的 input_size / classes 为准。
"""
import hashlib
import json
import logging
import random
import time
from pathlib import Path

from PIL import Image

from app.core.config import PROJECT_ROOT, settings
from app.schemas.common import BBox

logger = logging.getLogger(__name__)

NEU_CLASSES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]


class DetectionService:
    def __init__(self, model_name: str):
        if model_name not in ("yolov8n", "yolov11n"):
            raise ValueError(f"未知检测器: {model_name}")
        self.model_name = model_name
        self.onnx_path = settings.models_dir / f"{model_name}_neudet_v1.onnx"
        self.meta_path = self.onnx_path.with_suffix(".meta.json")
        self.classes = NEU_CLASSES
        self.input_size = 640
        self.session = None
        self.mock = not self._load_onnx()
        if self.mock:
            logger.warning("检测服务 %s 运行在 MOCK 模式（未找到 %s）", model_name, self.onnx_path.name)

    def _load_onnx(self) -> bool:
        if not self.onnx_path.exists():
            return False
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning("未安装 onnxruntime，%s 降级 MOCK", self.model_name)
            return False
        self.session = ort.InferenceSession(
            str(self.onnx_path), providers=["CPUExecutionProvider"]
        )
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.classes = meta.get("classes", NEU_CLASSES)
            self.input_size = int(meta.get("input_size", 640))
        logger.info("检测服务 %s 已加载 ONNX: %s", self.model_name, self.onnx_path.name)
        return True

    def infer(self, image: Image.Image) -> tuple[list[BBox], float]:
        t0 = time.perf_counter()
        if self.mock:
            boxes = self._mock_infer(image)
        else:
            boxes = self._onnx_infer(image)
        return boxes, (time.perf_counter() - t0) * 1000.0

    # ---------- MOCK ----------
    def _mock_infer(self, image: Image.Image) -> list[BBox]:
        seed = int(hashlib.md5(image.tobytes()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        w, h = image.size
        n = rng.choices([0, 1, 2], weights=[2, 5, 3])[0]
        boxes = []
        for _ in range(n):
            bw = int(w * rng.uniform(0.15, 0.5))
            bh = int(h * rng.uniform(0.15, 0.5))
            x1 = rng.randint(0, max(w - bw, 1))
            y1 = rng.randint(0, max(h - bh, 1))
            boxes.append(BBox(
                x1=float(x1), y1=float(y1),
                x2=float(x1 + bw), y2=float(y1 + bh),
                label=rng.choice(self.classes),
                confidence=round(rng.uniform(0.30, 0.95), 3),
                source="yolo",
            ))
        return boxes

    # ---------- ONNX（待真实权重校准）----------
    def _onnx_infer(self, image: Image.Image) -> list[BBox]:
        import numpy as np

        size = self.input_size
        orig_w, orig_h = image.size
        scale = min(size / orig_w, size / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        resized = image.convert("RGB").resize((new_w, new_h))
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[:new_h, :new_w] = np.asarray(resized)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        inp = self.session.get_inputs()[0].name
        out = self.session.run(None, {inp: blob})[0]  # [1, 4+nc, N] 或 [1, N, 4+nc]
        pred = out[0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T  # -> [N, 4+nc]

        boxes, scores, labels = [], [], []
        for row in pred:
            cls_scores = row[4:]
            cls_id = int(cls_scores.argmax())
            conf = float(cls_scores[cls_id])
            if conf < settings.conf_threshold:
                continue
            xc, yc, bw, bh = row[:4]
            x1 = (xc - bw / 2) / scale
            y1 = (yc - bh / 2) / scale
            boxes.append([x1, y1, (xc + bw / 2) / scale, (yc + bh / 2) / scale])
            scores.append(conf)
            labels.append(cls_id)

        keep = self._nms(boxes, scores, iou_thr=0.5)
        return [
            BBox(
                x1=round(boxes[i][0], 1), y1=round(boxes[i][1], 1),
                x2=round(boxes[i][2], 1), y2=round(boxes[i][3], 1),
                label=self.classes[labels[i]] if labels[i] < len(self.classes) else str(labels[i]),
                confidence=round(scores[i], 3),
                source="yolo",
            )
            for i in keep
        ]

    @staticmethod
    def _nms(boxes: list, scores: list, iou_thr: float = 0.5) -> list[int]:
        if not boxes:
            return []
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        keep = []
        while order:
            i = order.pop(0)
            keep.append(i)
            ax1, ay1, ax2, ay2 = boxes[i]
            rest = []
            for j in order:
                bx1, by1, bx2, by2 = boxes[j]
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
                area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                if inter / (area_a + area_b - inter + 1e-9) < iou_thr:
                    rest.append(j)
            order = rest
        return keep


# 单例，避免每次请求重新加载权重
_services: dict[str, DetectionService] = {}


def get_detection_service(model_name: str = "yolov8n") -> DetectionService:
    if model_name not in _services:
        _services[model_name] = DetectionService(model_name)
    return _services[model_name]