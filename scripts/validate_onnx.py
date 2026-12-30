#!/usr/bin/env python3
"""ONNX 权重入库校验：输入输出形状检查 + CPU 推理耗时基线 + sha256。

用法：
    python scripts/validate_onnx.py models/yolov8n_neudet_v1.onnx
    python scripts/validate_onnx.py models/efficientad_mvtec-bottle_v1.onnx --size 256 --runs 20
"""
import argparse
import hashlib
import json
import time
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="ONNX 文件路径")
    ap.add_argument("--size", type=int, default=640, help="动态输入尺寸时使用的边长")
    ap.add_argument("--runs", type=int, default=10, help="测速次数")
    args = ap.parse_args()

    if not args.model.exists():
        raise SystemExit(f"文件不存在: {args.model}")

    import numpy as np
    import onnxruntime as ort

    digest = sha256(args.model)
    print(f"文件: {args.model}")
    print(f"大小: {args.model.stat().st_size / 1e6:.1f} MB")
    print(f"sha256: {digest}")

    sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    for i in sess.get_inputs():
        print(f"输入: {i.name} shape={i.shape} dtype={i.type}")
    for o in sess.get_outputs():
        print(f"输出: {o.name} shape={o.shape} dtype={o.type}")

    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else (1 if idx == 0 else (3 if d == "channels" else args.size))
             for idx, d in enumerate(inp.shape)]
    # 常见 NCHW：动态批处理填 1，通道填 3，H/W 动态填 --size
    if len(shape) == 4:
        shape = [1, 3, args.size, args.size]
    dummy = np.zeros(shape, dtype=np.float32)

    for _ in range(2):  # warmup
        sess.run(None, {inp.name: dummy})
    t0 = time.perf_counter()
    for _ in range(args.runs):
        outputs = sess.run(None, {inp.name: dummy})
    elapsed = (time.perf_counter() - t0) / args.runs * 1000
    print(f"CPU 平均推理耗时: {elapsed:.1f} ms/张（{args.runs} 次，输入 {shape}）")
    for o, out in zip(sess.get_outputs(), outputs):
        print(f"  输出 {o.name}: shape={np.asarray(out).shape}")

    meta = args.model.with_suffix(".meta.json")
    if meta.exists():
        print(f"meta.json: {json.loads(meta.read_text(encoding='utf-8'))}")
    else:
        print("警告: 缺少同名 .meta.json（AGENTS.md §4.2 要求）")


if __name__ == "__main__":
    main()