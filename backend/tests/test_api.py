import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _png_bytes(color=(128, 128, 128), size=(320, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body["models"]) == {"yolov8n", "yolov11n", "efficientad", "vlm"}


def test_detect_mock(client):
    r = client.post(
        "/api/detect",
        files={"image": ("test.png", _png_bytes(), "image/png")},
        data={"detector": "yolov8n", "enable_vlm": "false"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["route"] in ("known_defect", "unknown_defect", "normal")
    assert "detection" in body["latency_ms"]
    for b in body["boxes"]:
        assert b["source"] == "yolo"
        assert 0.0 <= b["confidence"] <= 1.0


def test_detect_empty_image(client):
    r = client.post("/api/detect", files={"image": ("empty.png", b"", "image/png")})
    assert r.status_code == 400


def test_batch_task_flow(client):
    files = [("images", (f"img{i}.png", _png_bytes(color=(i * 30, 60, 60)), "image/png"))
             for i in range(3)]
    r = client.post("/api/tasks/batch", files=files)
    assert r.status_code == 202
    tid = r.json()["task_id"]

    import time
    for _ in range(50):
        t = client.get(f"/api/tasks/{tid}").json()
        if t["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.2)
    assert t["status"] == "succeeded"
    assert t["finished"] == 3
    assert len(t["results"]) == 3


def test_pseudo_label_and_review(client):
    r = client.post("/api/weak/pseudo-label",
                    files={"image": ("t.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    candidates = r.json()["candidates"]
    assert len(candidates) >= 1 and candidates[0]["source"] == "pseudo"

    r2 = client.post("/api/weak/review", json={
        "image_id": "abc123", "decision": "approved", "boxes": candidates})
    assert r2.status_code == 200


def test_anomaly(client):
    r = client.post("/api/anomaly",
                    files={"image": ("t.png", _png_bytes(), "image/png")},
                    data={"category": "bottle"})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["score"] <= 1.0