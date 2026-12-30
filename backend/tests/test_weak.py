"""弱监督伪标注 / VLM 服务边界测试（D owner）。

覆盖 AGENTS.md §8 要求：空图、无缺陷、超大图、未知类别标签、VLM 未配置/失败降级、
并发审核；另含对真实 qwen3-vl-flash 抓回的畸形 JSON 的解析回归。
全部离线：VLM 走 mock 或 monkeypatch，不打网络、不烧额度。
"""
import io
import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.schemas.common import BBox
from app.schemas.weak import ReviewDecision, ReviewRecord
from app.services import weak


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _png_bytes(color=(128, 128, 128), size=(200, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


# ---------- 类别名归一化 ----------

def test_normalize_label_aliases():
    assert weak._norm_label("裂纹") == "crazing"
    assert weak._norm_label("Scratch") == "scratches"
    assert weak._norm_label("pitted") == "pitted_surface"
    assert weak._norm_label("rolled-in scale") == "rolled-in_scale"
    assert weak._norm_label("根本不是缺陷") is None
    assert weak._norm_label("") is None


# ---------- VLM 返回容错解析（真实抓回样本）----------

def test_parse_fullimage_box_dropped():
    raw = '{"boxes":[{"label":"crazing","x1":0,"y1":0,"x2":999,"y2":999,"confidence":0.95}]}'
    assert weak._parse_boxes(raw, 200, 200) == []  # 整帧框不进训练


def test_parse_malformed_inclusion_comma_glue():
    raw = ('{"boxes":[{"label":"inclusion","x1":572,90,"y1":164,"x2":638,290,"confidence":0.85},'
           '{"label":"inclusion","x1="572,320,"y1":380,"x2":638,500,"confidence":0.82}]}')
    boxes = weak._parse_boxes(raw, 200, 200)
    assert len(boxes) == 2
    assert all(b.label == "inclusion" for b in boxes)
    # 第二框 y2 从余值 500 补出：500/999*200 ≈ 100
    assert boxes[1].y2 == pytest.approx(100.1, abs=0.5)
    assert boxes[1].y1 < boxes[1].y2 and boxes[1].x1 < boxes[1].x2


def test_parse_malformed_key_equals_quote():
    raw = '{"boxes":[{"label":"crazing","x1":375,"y1":320,"x2":548,"y2="469,"confidence":0.85}]}'
    boxes = weak._parse_boxes(raw, 200, 200)
    assert len(boxes) == 1 and boxes[0].label == "crazing"
    assert boxes[0].x1 < boxes[0].x2 and boxes[0].y1 < boxes[0].y2


def test_parse_fenced_and_chinese_label():
    raw = '```json\n{"boxes":[{"label":"划痕","x1":120,"y1":40,"x2":680,"y2":860,"confidence":0.9}]}\n```'
    boxes = weak._parse_boxes(raw, 200, 200)
    assert len(boxes) == 1 and boxes[0].label == "scratches"


def test_parse_empty_and_garbage():
    assert weak._parse_boxes('{"boxes":[]}', 200, 200) == []
    assert weak._parse_boxes("模型胡说八道，没有 JSON", 200, 200) == []
    assert weak._parse_boxes("", 200, 200) == []


# ---------- HTTP 边界：空图 / 损坏图 / 超大图 ----------

def test_pseudo_label_empty_image(client):
    r = client.post("/api/weak/pseudo-label", files={"image": ("x.png", b"", "image/png")})
    assert r.status_code == 400


def test_pseudo_label_corrupt_image(client):
    r = client.post("/api/weak/pseudo-label",
                    files={"image": ("x.png", b"not-an-image", "image/png")})
    assert r.status_code == 400


def test_pseudo_label_oversized_image(client):
    # 4000x4000 超大图：服务应正常返回（内部缩放），不崩溃
    r = client.post("/api/weak/pseudo-label",
                    files={"image": ("big.png", _png_bytes(size=(4000, 4000)), "image/png")})
    assert r.status_code == 200
    assert r.json()["image_id"].startswith("pseudo_")


# ---------- VLM 未配置 / 失败 → mock 降级（不阻断）----------

def test_vlm_disabled_uses_mock(client):
    r = client.post("/api/weak/pseudo-label",
                    files={"image": ("t.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    cands = r.json()["candidates"]
    assert len(cands) >= 1 and cands[0]["source"] == "pseudo"


def test_vlm_failure_falls_back_to_mock(monkeypatch):
    monkeypatch.setattr(weak, "_vlm_configured", lambda: True)

    def _boom(_img):
        raise RuntimeError("simulated VLM outage / 额度用尽")

    monkeypatch.setattr(weak, "_vlm_pseudo_label", _boom)
    image_id, boxes = weak.generate(Image.new("RGB", (200, 200), (100, 100, 100)))
    assert image_id.startswith("pseudo_")
    assert len(boxes) == 1 and boxes[0].source == "pseudo"  # 降级出 mock 框


def test_vlm_empty_result_returns_no_candidate(monkeypatch):
    monkeypatch.setattr(weak, "_vlm_configured", lambda: True)
    monkeypatch.setattr(weak, "_vlm_pseudo_label", lambda _img: [])
    _, boxes = weak.generate(Image.new("RGB", (200, 200), (10, 10, 10)))
    assert boxes == []  # VLM 判无缺陷 → 空候选，不强行 mock


# ---------- 人工审核落盘闭环 ----------

def _approved_record(image_id: str) -> ReviewRecord:
    return ReviewRecord(
        image_id=image_id,
        decision=ReviewDecision.APPROVED,
        boxes=[BBox(x1=50, y1=50, x2=150, y2=150, label="scratches",
                    confidence=0.9, source="pseudo")],
    )


def test_review_approved_writes_yolo_label():
    img = Image.new("RGB", (200, 200), (120, 120, 120))
    image_id, _ = weak.generate(img)  # 存原图
    weak.submit_review(_approved_record(image_id))

    d = weak._processed_dir()
    label = (d / "pseudo_labels" / f"{image_id}.txt").read_text(encoding="utf-8").strip()
    # scratches 类别 id=5；中心 (0.5,0.5)，宽高 0.5
    assert label == "5 0.500000 0.500000 0.500000 0.500000"
    log = (d / "pseudo_review.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert any(image_id in line and '"approved"' in line for line in log)


def test_review_rejected_writes_no_label():
    img = Image.new("RGB", (200, 200), (120, 120, 120))
    image_id, _ = weak.generate(img)
    weak.submit_review(ReviewRecord(image_id=image_id, decision=ReviewDecision.REJECTED, boxes=[]))

    d = weak._processed_dir()
    assert not (d / "pseudo_labels" / f"{image_id}.txt").exists()  # 驳回不回灌
    log = (d / "pseudo_review.jsonl").read_text(encoding="utf-8")
    assert '"rejected"' in log  # 但审计留痕


def test_review_history_endpoint(client):
    img = Image.new("RGB", (200, 200), (120, 120, 120))
    image_id, _ = weak.generate(img)
    weak.submit_review(_approved_record(image_id))
    r = client.get("/api/weak/reviews")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] >= 1
    assert any(it["image_id"] == image_id for it in body["items"])


def test_concurrent_reviews_are_threadsafe():
    img = Image.new("RGB", (200, 200), (120, 120, 120))
    image_id, _ = weak.generate(img)
    n = 20

    def _worker(i):
        rec = ReviewRecord(
            image_id=image_id, decision=ReviewDecision.APPROVED,
            boxes=[BBox(x1=float(i), y1=10, x2=100, y2=100, label="inclusion",
                        confidence=0.7, source="pseudo")],
        )
        weak.submit_review(rec)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    log = weak._processed_dir() / "pseudo_review.jsonl"
    lines = [ln for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    entries = [json.loads(line) for line in lines]
    assert sorted(entry["boxes"][0]["x1"] for entry in entries) == list(range(n))
    assert len(lines) == n  # 无丢行、无写坏
