import numpy as np
from PIL import Image

from app.services.anomaly import AnomalyService, _HEAT_FULL, _HEAT_ZERO, _severity


def test_severity_threshold_and_saturation_are_fixed():
    anomaly_map = np.array([0.49, 0.50, 0.52, _HEAT_FULL, 0.95], dtype=np.float32)

    sev = _severity(anomaly_map)

    # 低于/等于阈值 的区域不上色，达到饱和点（>=0.8）后即为最强色
    assert sev[0] == 0.0 and sev[1] == 0.0
    assert sev[3] == 1.0 and sev[4] == 1.0
    # 阈值之上随强度单调不降，不会像窄窗口那样一刀切
    assert np.all(np.diff(sev[1:]) >= 0)


def test_overlay_keeps_normal_area_unchanged_and_highlights_anomaly():
    image = Image.new("RGB", (6, 6), (128, 128, 128))

    # 全图低于阈值：不应被染色
    below = np.full((6, 6), 0.40, dtype=np.float32)
    pixels = np.asarray(AnomalyService._overlay(image, below))
    assert pixels[0, 0].tolist() == [128, 128, 128]

    # 中心缺陷块：该区域渐变成深红，远处正常区仍保持原样
    anomaly_map = np.full((6, 6), 0.40, dtype=np.float32)
    anomaly_map[2:4, 2:4] = 1.0
    pixels = np.asarray(AnomalyService._overlay(image, anomaly_map))
    assert pixels[0, 0].tolist() == [128, 128, 128]  # 远处正常区不变
    r, g, b = (int(pixels[3, 3, i]) for i in range(3))
    assert r - b > 120 and g < 90  # 缺陷区呈深红（红通道显著高于绿/蓝）
