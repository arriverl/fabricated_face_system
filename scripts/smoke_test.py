#!/usr/bin/env python3
"""快速冒烟测试：加载模型并生成一张人脸。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.generator import FaceGenerator, model_is_ready


def main() -> int:
    config = load_config()
    if not model_is_ready(config):
        print("模型未就绪，请先运行: python scripts/download_model.py")
        return 1

    config.generation.num_inference_steps = 15
    gen = FaceGenerator(config)

    print("加载模型...")
    gen.load()
    print(f"已加载: {gen.loaded_model_id}")

    print("生成中（15 步）...")
    result = gen.generate_from_text(
        "young asian woman, gentle smile, professional headshot, soft lighting",
        seed=42,
    )
    print(f"Seed: {result.seed}")
    for p in result.saved_paths:
        print(f"已保存: {p}")
    print("冒烟测试通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
