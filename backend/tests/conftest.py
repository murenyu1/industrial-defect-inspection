import os

# 测试不调用 VLM（省额度、保证离线可测）
os.environ["ENABLE_VLM"] = "false"
os.environ["ENABLE_WEAK_PIPELINE"] = "true"

import pytest


@pytest.fixture(autouse=True)
def _isolate_pseudo_dir(tmp_path, monkeypatch):
    """把弱监督伪标注的落盘目录重定向到临时目录，避免测试污染真实 data/processed。"""
    from app.services import weak

    d = tmp_path / "processed"
    (d / "pseudo_images").mkdir(parents=True)
    (d / "pseudo_labels").mkdir(parents=True)
    monkeypatch.setattr(weak, "_processed_dir", lambda: d)
    yield
