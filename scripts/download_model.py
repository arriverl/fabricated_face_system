#!/usr/bin/env python3
"""从 ModelScope 下载 SD 1.5（首次使用，约 4GB 核心权重）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.generator import model_is_ready, resolve_model_dir


def main() -> int:
    config = load_config()
    target = resolve_model_dir(config)

    if model_is_ready(config):
        print(f"模型已就绪: {target}")
        return 0

    print(f"ModelScope: {config.model.modelscope_id}")
    print(f"保存到: {target}")
    print("开始下载（支持断点续传）...")

    try:
        from modelscope import snapshot_download
    except ImportError:
        print("请先安装: pip install modelscope")
        return 1

    snapshot_download(config.model.modelscope_id, cache_dir=str(config.root_dir / "models"))
    print("下载完成。" if model_is_ready(config) else "下载结束，请检查 models 目录。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
