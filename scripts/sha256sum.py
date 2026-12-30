#!/usr/bin/env python3
"""计算文件 sha256，用于 models/README.md 权重登记。

用法：python scripts/sha256sum.py models/yolov8n_neudet_v1.onnx
"""
import argparse
import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    for p in args.files:
        if p.exists():
            print(f"{sha256(p)}  {p}")
        else:
            print(f"[不存在] {p}")


if __name__ == "__main__":
    main()