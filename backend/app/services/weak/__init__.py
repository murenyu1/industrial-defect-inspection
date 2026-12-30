"""弱监督伪标注服务（D owner）。

候选框来源（两档降级，绝不阻断主流程）：
1. **视觉大模型 grounding**（qwen3-vl-flash，OpenAI 兼容 /chat/completions）：直接让 VLM 给出
   缺陷边界框与类别——大模型弱监督，走 API、**无本地 GPU/torch 依赖**；
2. VLM 未配置/失败时降级 **mock**（确定性中心候选框），保证前端联调可用。

人工审核落盘（“通过样本回灌训练集”）：
- ``data/processed/pseudo_images/<image_id>.jpg``  原始上传图（生成候选框时即保存）；
- ``data/processed/pseudo_labels/<image_id>.txt``  通过/修改后通过的 YOLO 标签（``cls cx cy w h`` 归一化）；
- ``data/processed/pseudo_review.jsonl``           全量审核审计记录（含驳回）。

重型 **CLIP 零样本 → Grad-CAM 定位 → MobileSAM 抠框** 的全量自动伪标注在 Kaggle notebook
``notebooks/weak_pseudo_label_demo.ipynb`` 完成（需 torch/GPU）；本服务提供大模型实时候选 + 人工审核闭环。
"""
import base64
import hashlib
import io
import json
import logging
import random
import re
import threading
import time
from pathlib import Path

import httpx
from PIL import Image

from app.core.config import settings
from app.schemas.common import BBox
from app.schemas.weak import ReviewDecision, ReviewRecord

logger = logging.getLogger(__name__)

# NEU-DET 6 类（与 A/B YOLO 训练类别、顺序一致）
NEU_CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
# VLM 可能的英文/中文写法 -> 规范类名
_CLASS_ALIASES = {
    "crazing": "crazing", "crack": "crazing", "裂纹": "crazing", "龟裂": "crazing",
    "inclusion": "inclusion", "夹杂": "inclusion", "杂质": "inclusion",
    "patches": "patches", "patch": "patches", "斑块": "patches",
    "pitted": "pitted_surface", "pitting": "pitted_surface", "麻点": "pitted_surface", "pit": "pitted_surface",
    "rolled": "rolled-in_scale", "roll": "rolled-in_scale", "氧化皮": "rolled-in_scale", "轧入": "rolled-in_scale",
    "scratch": "scratches", "scratches": "scratches", "划痕": "scratches", "刮伤": "scratches",
}

_lock = threading.Lock()
_reviews: list[ReviewRecord] = []


def _processed_dir() -> Path:
    from app.core.config import PROJECT_ROOT
    d = PROJECT_ROOT / "data" / "processed"
    (d / "pseudo_images").mkdir(parents=True, exist_ok=True)
    (d / "pseudo_labels").mkdir(parents=True, exist_ok=True)
    return d


def _norm_label(raw: str) -> str | None:
    s = (raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in NEU_CLASSES:
        return s
    for alias, canon in _CLASS_ALIASES.items():
        if alias in s:
            return canon
    return None


def _image_to_data_url(image: Image.Image, max_side: int = 1024) -> str:
    img = image.convert("RGB")
    if max(img.size) > max_side:
        r = max_side / max(img.size)
        img = img.resize((int(img.size[0] * r), int(img.size[1] * r)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _vlm_configured() -> bool:
    from app.services.vlm import vlm_client
    return vlm_client.configured


def _build_prompt() -> str:
    cls = ", ".join(NEU_CLASSES)
    return (
        "你是工业钢带表面缺陷检测专家。找出图中所有表面缺陷，用紧贴缺陷的边界框定位。\n"
        f"缺陷类别只能是这 6 个英文之一：{cls}（裂纹/夹杂/斑块/麻点/轧入氧化皮/划痕）。\n"
        "坐标规则：左上角原点，x1<x2、y1<y2，按宽高比例归一化到 0~999 的【整数】，"
        "数字里【不要写逗号或小数点】；每个框必须恰好有 x1、y1、x2、y2 四个坐标。\n"
        "框必须紧贴缺陷本身，绝对不要把整幅图都框进去；即使是弥漫性裂纹，也要框住裂纹最集中的区域。\n"
        "只输出一个 JSON 对象，不要任何解释、不要 markdown 代码块，格式：\n"
        '{"boxes":[{"label":"scratches","x1":120,"y1":40,"x2":180,"y2":160,"confidence":0.9}]}\n'
        '若无缺陷返回 {"boxes":[]}；多个缺陷给多个框。'
    )


# --- VLM 伪标注返回容错解析（兼容 qwen3-vl-flash 偶发畸形 JSON）---
_LABEL_KV_RE = re.compile(r'''['\"]?\s*label\s*['\"]?\s*[:=]\s*['\"]([^'\"}]+)['\"]''', re.I)
_COORD_KV_RE = re.compile(r'''['\"]?\s*(x[12]|y[12])\s*['\"]?\s*[:=]\s*['\"]?\s*(-?\d+)''', re.I)
_CONF_KV_RE = re.compile(r'''['\"]?\s*confidence\s*['\"]?\s*[:=]\s*['\"]?\s*(\d+(?:\.\d+)?)''', re.I)
_BOX_SEG_RE = re.compile(r"\{[^{}]*?(?:label|x1)[^{}]*?\}", re.S | re.I)
_FULLIMAGE_RATIO = 0.97


def _segment_to_rawbox(seg: str) -> dict | None:
    """从单个 {...} 片段容错提取一个框；键缺失/逗号粘连时用段内余值补角点。"""
    lab = _LABEL_KV_RE.search(seg)
    if not lab:
        return None
    coords: dict[str, float] = {}
    used_spans: list[tuple[int, int]] = []
    for m in _COORD_KV_RE.finditer(seg):
        try:
            coords[m.group(1).lower()] = float(m.group(2))  # 重复键后值覆盖
            used_spans.append(m.span(2))
        except ValueError:
            continue
    box: dict = {"label": lab.group(1).strip()}
    conf = _CONF_KV_RE.search(seg)
    box["confidence"] = conf.group(1) if conf else 0.5

    need = {"x1", "y1", "x2", "y2"} - set(coords)
    if need:
        # 只在 confidence 之前的片段里找余值，避免把 0.85 的 "85" 当坐标
        coord_part = re.split(r"confidence", seg, flags=re.I)[0]
        consumed = {i for a, b in used_spans for i in range(a, b)}
        extras = [float(m.group()) for m in re.finditer(r"\d+", coord_part)
                  if m.start() not in consumed and 1 < float(m.group()) <= 999]
        for _ in range(4):
            if not need:
                break
            progressed = False
            if "y2" in need and "y1" in coords:
                cand = [v for v in extras if v > coords["y1"]]
                if cand:
                    coords["y2"] = min(cand); extras.remove(coords["y2"]); need.discard("y2"); progressed = True
            if "x2" in need and "x1" in coords:
                cand = [v for v in extras if v > coords["x1"]]
                if cand:
                    coords["x2"] = min(cand); extras.remove(coords["x2"]); need.discard("x2"); progressed = True
            if "y1" in need and "y2" in coords:
                cand = [v for v in extras if v < coords["y2"]]
                if cand:
                    coords["y1"] = max(cand); extras.remove(coords["y1"]); need.discard("y1"); progressed = True
            if "x1" in need and "x2" in coords:
                cand = [v for v in extras if v < coords["x2"]]
                if cand:
                    coords["x1"] = max(cand); extras.remove(coords["x1"]); need.discard("x1"); progressed = True
            if not progressed:
                break
    if not all(k in coords for k in ("x1", "y1", "x2", "y2")):
        return None
    box.update({k: coords[k] for k in ("x1", "y1", "x2", "y2")})
    return box


def _parse_boxes(content: str, w: int, h: int) -> list[BBox]:
    """容错解析 VLM 返回：markdown 围栏 / 畸形键名("y2="469) / 逗号粘连 / 缺角点 / 整图框。"""
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e == -1 or e < s:
        return []
    body = text[s:e + 1]

    raw_boxes: list[dict] = []
    try:
        data = json.loads(body)
        if isinstance(data, dict):
            raw_boxes = [b for b in data.get("boxes", []) if isinstance(b, dict)]
    except Exception:
        raw_boxes = []
    if not raw_boxes:
        for m in _BOX_SEG_RE.finditer(body):
            rb = _segment_to_rawbox(m.group(0))
            if rb:
                raw_boxes.append(rb)

    boxes: list[BBox] = []
    for rb in raw_boxes:
        try:
            label = _norm_label(str(rb.get("label", "")))
            if label is None:
                continue
            x1 = max(0.0, min(999.0, float(rb["x1"]))) / 999.0 * w
            y1 = max(0.0, min(999.0, float(rb["y1"]))) / 999.0 * h
            x2 = max(0.0, min(999.0, float(rb["x2"]))) / 999.0 * w
            y2 = max(0.0, min(999.0, float(rb["y2"]))) / 999.0 * h
            x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
            if (x2 - x1) >= _FULLIMAGE_RATIO * w and (y2 - y1) >= _FULLIMAGE_RATIO * h:
                logger.info("VLM 整图框已丢弃（弥漫缺陷未定位）: label=%s", label)
                continue
            if (x2 - x1) < 3 or (y2 - y1) < 3:  # 过滤过小框
                continue
            conf = max(0.0, min(1.0, float(rb.get("confidence", 0.5))))
            boxes.append(BBox(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1),
                              label=label, confidence=round(conf, 3), source="pseudo"))
        except Exception:
            continue
    return boxes


def _vlm_pseudo_label(image: Image.Image) -> list[BBox]:
    w, h = image.size
    payload = {
        "model": settings.vlm_model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": _build_prompt()},
            {"type": "image_url", "image_url": {"url": _image_to_data_url(image)}},
        ]}],
        "temperature": 0.1,
    }
    url = settings.vlm_base_url.rstrip("/") + "/chat/completions"
    t0 = time.perf_counter()
    with httpx.Client(timeout=settings.vlm_timeout_seconds) as client:
        resp = client.post(url, headers={"Authorization": f"Bearer {settings.vlm_api_key}"}, json=payload)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
    boxes = _parse_boxes(content, w, h)
    logger.info("VLM 伪标注出框 %d 个，耗时 %.1fs", len(boxes), time.perf_counter() - t0)
    return boxes


def _mock_pseudo_label(image: Image.Image) -> list[BBox]:
    seed = int(hashlib.md5(image.tobytes()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    w, h = image.size
    bw, bh = int(w * rng.uniform(0.25, 0.45)), int(h * rng.uniform(0.25, 0.45))
    x1, y1 = (w - bw) // 2, (h - bh) // 2
    return [BBox(x1=float(x1), y1=float(y1), x2=float(x1 + bw), y2=float(y1 + bh),
                 label=NEU_CLASSES[rng.randrange(len(NEU_CLASSES))],
                 confidence=round(rng.uniform(0.4, 0.7), 3), source="pseudo")]


def generate(image: Image.Image) -> tuple[str, list[BBox]]:
    """生成候选伪框并保存原图；返回 (image_id, 候选框)。"""
    d = _processed_dir()
    img = image.convert("RGB")
    image_id = "pseudo_" + hashlib.md5(img.tobytes()).hexdigest()[:12]
    img.save(d / "pseudo_images" / f"{image_id}.jpg", quality=92)

    boxes: list[BBox]
    if _vlm_configured():
        try:
            boxes = _vlm_pseudo_label(img)
            if boxes:
                return image_id, boxes
            logger.info("VLM 未检出缺陷框，返回空候选")
            return image_id, []
        except Exception:
            logger.exception("VLM 伪标注失败，降级 mock")
    boxes = _mock_pseudo_label(img)
    return image_id, boxes


def _submit_review_unlocked(record: ReviewRecord) -> None:
    _reviews.append(record)
    d = _processed_dir()
    # 审计日志（全量，含驳回）
    with (d / "pseudo_review.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "image_id": record.image_id,
            "decision": record.decision.value,
            "boxes": [b.model_dump() for b in record.boxes],
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, ensure_ascii=False) + "\n")
    # 通过 / 修改后通过：写 YOLO 标签（cls cx cy w h 归一化）
    if record.decision in (ReviewDecision.APPROVED, ReviewDecision.MODIFIED) and record.boxes:
        img_path = d / "pseudo_images" / f"{record.image_id}.jpg"
        w = h = 200
        if img_path.exists():
            with Image.open(img_path) as im:
                w, h = im.size
        lines = []
        for b in record.boxes:
            cid = NEU_CLASSES.index(b.label) if b.label in NEU_CLASSES else 0
            cx, cy = (b.x1 + b.x2) / 2 / w, (b.y1 + b.y2) / 2 / h
            bw, bh = max(0.0, (b.x2 - b.x1)) / w, max(0.0, (b.y2 - b.y1)) / h
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (d / "pseudo_labels" / f"{record.image_id}.txt").write_text("\n".join(lines), encoding="utf-8")
    logger.info("伪标注审核: image=%s decision=%s boxes=%d",
                record.image_id, record.decision.value, len(record.boxes))


def submit_review(record: ReviewRecord) -> None:
    with _lock:
        _submit_review_unlocked(record)


def list_reviews() -> list[ReviewRecord]:
    with _lock:
        return list(_reviews)


def iter_audit_log() -> list[dict]:
    """从 data/processed/pseudo_review.jsonl 读全量审核记录（跨重启可查，最新在前）。"""
    path = _processed_dir() / "pseudo_review.jsonl"
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("审核日志跳过非法行: %.80s", line)
    out.reverse()
    return out
