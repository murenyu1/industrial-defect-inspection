"""无监督异常检测服务：EfficientAD ONNX（仅正常样本训练），输出异常分数与像素热力图。

权重缺失时降级 mock：生成确定性伪热力图，保证前端联调。

EfficientAD（anomalib 2.x 导出）ONNX 契约（C 已在合成数据上探明）：
- 输入名 ``input``，shape ``[N, 3, H, W]``（H/W 固定为训练 image_size，EfficientAD 默认 256），
  RGB、float32、取值 [0,1]。图内已内置 Resize + ImageNet 归一化，后端**不要**再减均值除方差。
- 输出（按名取用）：
  - ``anomaly_map`` ``[N,1,H,W]`` float，已归一化到 [0,1]，**0.5 即像素级阈值**（>0.5 为异常像素）；
  - ``pred_score`` ``[N,1]`` float，图级异常分，**0.5 即图级阈值**；
  - ``pred_label`` ``[N,1]`` bool，图级判定；``pred_mask`` ``[N,1,H,W]`` bool，像素级判定。
- 因此后端不能再对 anomaly_map 做逐图 min-max（会破坏阈值语义）；展示时以 0.5 为阈值零点、
  0.8 为固定饱和点，按黄→橙→红渐变叠加（弱缺陷淡黄、强缺陷深红）。
"""
import hashlib
import logging
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from app.core.config import settings
from app.schemas.detection import AnomalyResult

logger = logging.getLogger(__name__)

# EfficientAD 归一化后 0.5 即像素级阈值：低于 0.5 的区域不染色（正常）。
# 显示采用“固定阈值零点 + 固定饱和点”（而非逐图 min-max），保留跨图可比性；
# 饱和点不宜离阈值太近，否则强缺陷会被一刀切钳成均匀纯红、看不出严重度差异。
# 阈值之上用非线性 gamma 抬升，避免刚过阈值的弱缺陷显示得过暗。
_HEAT_ZERO = 0.5
_HEAT_FULL = 0.8
_HEAT_GAMMA = 0.7
_HEAT_MAX_ALPHA = 0.88

# 黄→橙→红 渐变色表：severity ∈ [0,1] 线性插值出叠加色（越低越接近淡黄，越高越接近深红）
_SEV_STOPS = (0.00, 0.35, 0.60, 0.80, 1.00)
_RGB_STOPS = (
    (250, 240, 130),  # 弱响应：淡黄
    (250, 200, 70),   # 偏弱：黄橙
    (246, 140, 40),   # 中等：橙
    (228, 50, 28),    # 较强：红
    (160, 8, 18),     # 最强：深红
)
_SEV_STOPS_ARR = np.asarray(_SEV_STOPS, dtype=np.float32)
_RGB_STOPS_ARR = np.asarray(_RGB_STOPS, dtype=np.float32)


def _severity(anomaly_map: np.ndarray) -> np.ndarray:
    """把归一化异常分映射成显示强度 [0,1]：<0.5 → 0（不上色），>=0.8 → 1（最深红）。"""
    u = np.clip((anomaly_map - _HEAT_ZERO) / (_HEAT_FULL - _HEAT_ZERO), 0.0, 1.0)
    return np.power(u, _HEAT_GAMMA)


def _heat_color(sev: np.ndarray) -> np.ndarray:
    """按黄→橙→红色表把显示强度映射成 RGB（0~255，shape = sev + (3,)）。"""
    flat = sev.reshape(-1)
    r = np.interp(flat, _SEV_STOPS_ARR, _RGB_STOPS_ARR[:, 0])
    g = np.interp(flat, _SEV_STOPS_ARR, _RGB_STOPS_ARR[:, 1])
    b = np.interp(flat, _SEV_STOPS_ARR, _RGB_STOPS_ARR[:, 2])
    return np.stack([r, g, b], axis=1).reshape((*sev.shape, 3))


class AnomalyService:
    def __init__(self):
        # 按权重路径缓存 ONNX 会话，避免每次请求重新加载
        self._sessions: dict[str, object] = {}
        self.mock = True

    def _onnx_path(self, category: str) -> Path:
        return settings.models_dir / f"efficientad_mvtec-{category}_v1.onnx"

    def available(self, category: str) -> bool:
        return self._onnx_path(category).exists()

    def analyze(self, image: Image.Image, category: str) -> AnomalyResult:
        t0 = time.perf_counter()
        onnx_path = self._onnx_path(category)
        if onnx_path.exists():
            try:
                result = self._onnx_analyze(image, onnx_path)
                logger.info("anomaly ONNX 耗时 %.1fms", (time.perf_counter() - t0) * 1000)
                return result
            except Exception:
                logger.exception("EfficientAD 推理失败，降级 mock: %s", onnx_path.name)
        seed = int(hashlib.md5(image.tobytes()).hexdigest()[:8], 16)
        return self._mock_analyze(image, seed)

    # ---------- MOCK ----------
    def _mock_analyze(self, image: Image.Image, seed: int) -> AnomalyResult:
        rng = np.random.default_rng(seed)
        score = float(rng.uniform(0.05, 0.95))
        # 高斯光斑伪异常分（阈值空间）：背景略低于 0.5，中心随 score 抬升（越严重越接近 0.8）
        yy, xx = np.mgrid[0:64, 0:64]
        cx, cy = rng.integers(16, 48, size=2)
        gauss = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 10.0 ** 2))
        anomaly_map = (0.47 + 0.33 * score * gauss).astype(np.float32)
        overlay = self._overlay(image, anomaly_map)
        url = self._save(overlay)
        is_anomaly = score >= settings.anomaly_threshold
        return AnomalyResult(score=round(score, 4), is_anomaly=is_anomaly, heatmap_url=url)

    @staticmethod
    def _overlay(image: Image.Image, anomaly_map: np.ndarray) -> Image.Image:
        """把归一化异常分（HxW，0.5=像素阈值）放大到原图尺寸后，按黄→橙→红渐变叠加。"""
        w, h = image.size
        map_img = Image.fromarray(anomaly_map)
        if map_img.size != (w, h):
            map_img = map_img.resize((w, h), Image.LANCZOS)
        sev = _severity(np.asarray(map_img, dtype=np.float32))
        rgb = _heat_color(sev)
        alpha = (_HEAT_MAX_ALPHA * np.power(sev, 1.1))[..., None]
        base = np.asarray(image.convert("RGB"), dtype=np.float32)
        overlay = base * (1.0 - alpha) + rgb * alpha
        return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))

    def _save(self, img: Image.Image) -> str:
        name = f"heatmap_{uuid.uuid4().hex[:8]}.png"
        img.save(settings.upload_path / name)
        return f"/uploads/{name}"

    # ---------- ONNX：EfficientAD（anomalib 导出，契约见模块 docstring）----------
    def _get_session(self, onnx_path: Path):
        import onnxruntime as ort

        key = str(onnx_path)
        sess = self._sessions.get(key)
        if sess is None:
            sess = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
            self._sessions[key] = sess
            self.mock = False
            logger.info("已加载 EfficientAD ONNX: %s", onnx_path.name)
        return sess

    def _onnx_analyze(self, image: Image.Image, onnx_path: Path) -> AnomalyResult:
        sess = self._get_session(onnx_path)

        # --- 预处理：RGB -> resize 到模型输入尺寸 -> /255 -> NCHW float32 [0,1] ---
        inp = sess.get_inputs()[0]
        size = inp.shape[-1] if isinstance(inp.shape[-1], int) else 256
        resized = image.convert("RGB").resize((size, size), Image.BILINEAR)
        blob = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0

        outputs = sess.run(None, {inp.name: blob})
        out = {o.name: np.asarray(v) for o, v in zip(sess.get_outputs(), outputs)}

        # --- 像素级热力图（anomaly_map，已归一化 [0,1]，0.5=阈值）---
        if "anomaly_map" in out:
            anomaly_map = out["anomaly_map"]
        else:
            # 兜底：取 4 维 float 输出
            anomaly_map = next(
                (v for v in outputs if v.ndim == 4 and np.issubdtype(v.dtype, np.floating)),
                None,
            )
        if anomaly_map is None:
            raise RuntimeError("EfficientAD ONNX 未输出 anomaly_map（4 维 float）")
        anomaly_map = anomaly_map.squeeze().astype(np.float32)  # [H, W]

        # --- 图级异常分 / 判定 ---
        if "pred_score" in out:
            score = float(out["pred_score"].reshape(-1)[0])
        else:
            score = float(anomaly_map.max())
        if "pred_label" in out:
            is_anomaly = bool(out["pred_label"].reshape(-1)[0])
        else:
            is_anomaly = score >= settings.anomaly_threshold

        # --- 热力图：0.5 阈值以下不上色，>=0.8 为最深红（黄→橙→红渐变叠加）---
        overlay = self._overlay(image, anomaly_map)
        url = self._save(overlay)
        return AnomalyResult(score=round(score, 4), is_anomaly=is_anomaly, heatmap_url=url)


anomaly_service = AnomalyService()
