"""VLM 报告服务（OpenAI 兼容 /chat/completions；本项目用阿里云百炼 qwen3-vl-flash）。

- 未配置 key / 未启用 / 调用失败：降级返回 vlm_status，绝不阻断主流程（AGENTS.md §5）。
- 密钥只从环境变量读取，不打日志、不落盘。
"""
import base64
import json
import logging
import time

import httpx
from PIL import Image

from app.core.config import settings
from app.schemas.detection import AnomalyResult
from app.schemas.common import BBox
from app.schemas.report import Report, Severity, VlmStatus

logger = logging.getLogger(__name__)

_PLACEHOLDER = ("", "请填入", "your_", "xxx")


class VLMClient:
    @property
    def configured(self) -> bool:
        key, model = settings.vlm_api_key.strip(), settings.vlm_model.strip()
        if not settings.enable_vlm or not key or not model:
            return False
        return not any(p in key.lower() for p in _PLACEHOLDER if p)

    def generate_report(
        self,
        image: Image.Image,
        boxes: list[BBox],
        anomaly: AnomalyResult | None,
    ) -> Report:
        if not self.configured:
            logger.info("VLM 未配置/未启用，跳过报告生成")
            return Report(
                summary="VLM 未配置或未启用，仅返回结构化检测结果。",
                severity=self._infer_severity(boxes, anomaly),
                vlm_status=VlmStatus.DISABLED,
            )

        prompt = self._build_prompt(boxes, anomaly)
        data_url = self._image_to_data_url(image)
        payload = {
            "model": settings.vlm_model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": data_url}},
                ],
            }],
            "temperature": 0.2,
        }
        url = settings.vlm_base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {settings.vlm_api_key}"}

        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=settings.vlm_timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
            logger.info("VLM 调用成功，耗时 %.1fs", time.perf_counter() - t0)
        except Exception:
            logger.exception("VLM 调用失败，降级返回结构化结果")
            return Report(
                summary="VLM 报告生成失败（网络/额度/配置问题），以下为结构化检测结果。",
                severity=self._infer_severity(boxes, anomaly),
                suggestions=["检查网络与 VLM 配置后重试"],
                vlm_status=VlmStatus.FAILED,
            )
        return self._parse(content, boxes, anomaly)

    # ---------- 内部 ----------
    @staticmethod
    def _image_to_data_url(image: Image.Image, fmt: str = "JPEG", max_side: int = 1024) -> str:
        import io

        img = image.convert("RGB")
        if max(img.size) > max_side:
            ratio = max_side / max(img.size)
            img = img.resize((int(img.size[0] * ratio), int(img.size[1] * ratio)))
        buf = io.BytesIO()
        img.save(buf, format=fmt, quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/{fmt.lower()};base64,{b64}"

    @staticmethod
    def _build_prompt(boxes: list[BBox], anomaly: AnomalyResult | None) -> str:
        if boxes:
            defect_desc = "；".join(
                f"{b.label}（置信度 {b.confidence:.2f}，位置 [{b.x1:.0f},{b.y1:.0f},{b.x2:.0f},{b.y2:.0f}]）"
                for b in boxes
            )
        else:
            defect_desc = "检测器未输出已知缺陷框"
        anomaly_desc = "无" if anomaly is None else f"异常分数 {anomaly.score:.2f}（{'异常' if anomaly.is_anomaly else '正常'}）"
        return (
            "你是工业表面缺陷质检工程师。根据待测图片与结构化检测结果，给出质检结论。\n"
            f"检测结果：{defect_desc}\n无监督异常模型：{anomaly_desc}\n"
            "请严格只输出 JSON，不要输出其他内容，格式：\n"
            '{"summary": "一句话缺陷描述", "severity": "none|minor|moderate|severe", '
            '"suggestions": ["处置建议1", "处置建议2"]}\n'
            "severity 判定：无缺陷 none；轻微 minor；中等 moderate；严重 severe。"
        )

    @staticmethod
    def _infer_severity(boxes: list[BBox], anomaly: AnomalyResult | None) -> Severity:
        if boxes:
            max_conf = max(b.confidence for b in boxes)
            if max_conf >= 0.8:
                return Severity.SEVERE
            if max_conf >= 0.6:
                return Severity.MODERATE
            return Severity.MINOR
        if anomaly is not None and anomaly.is_anomaly:
            return Severity.MODERATE
        return Severity.NONE

    def _parse(self, content: str, boxes: list[BBox], anomaly: AnomalyResult | None) -> Report:
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text[text.find("{"): text.rfind("}") + 1]
        try:
            data = json.loads(text)
            severity = Severity(data.get("severity", "none"))
            return Report(
                summary=str(data.get("summary", "")),
                severity=severity,
                suggestions=[str(s) for s in data.get("suggestions", [])],
                vlm_status=VlmStatus.OK,
            )
        except Exception:
            logger.warning("VLM 返回非合法 JSON，回退结构化结论: %.200s", content)
            return Report(
                summary=content[:500],
                severity=self._infer_severity(boxes, anomaly),
                vlm_status=VlmStatus.OK,
            )


vlm_client = VLMClient()