#!/usr/bin/env python3
"""命令行：文字描述生成人脸。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 抑制 TensorFlow 冗余日志
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config
from src.generator import FaceGenerator, model_is_ready
from src.prompt_builder import FaceAttributes


def main() -> int:
    parser = argparse.ArgumentParser(description="捏造人脸系统 — 文字生成人脸")
    parser.add_argument("prompt", nargs="?", default="", help="文字描述（中文/英文）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--num", type=int, default=1, help="生成数量")
    parser.add_argument("--steps", type=int, default=None, help="推理步数（默认读 config）")
    parser.add_argument("--gender", default="", help="性别：男/女")
    parser.add_argument("--age", default="", help="年龄：青年/中年/老年等")
    parser.add_argument("--face-shape", default="", dest="face_shape", help="脸型")
    parser.add_argument("--config", type=Path, default=None, help="配置文件路径")
    args = parser.parse_args()

    if not args.prompt and not any([args.gender, args.age, args.face_shape]):
        parser.print_help()
        return 1

    config = load_config(args.config)
    if not model_is_ready(config):
        print("模型未就绪，请先运行: python scripts/download_model.py")
        return 1

    if args.steps:
        config.generation.num_inference_steps = args.steps

    gen = FaceGenerator(config, on_progress=print)

    attrs = FaceAttributes(
        description=args.prompt,
        gender=args.gender,
        age=args.age,
        face_shape=args.face_shape,
    )
    result = gen.generate(attrs, seed=args.seed, num_images=args.num)

    print(f"\n模型: {gen.loaded_model_id}")
    print(f"Prompt: {result.prompt}")
    print(f"Seed: {result.seed}")
    for p in result.saved_paths:
        print(f"已保存: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
