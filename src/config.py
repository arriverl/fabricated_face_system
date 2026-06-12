from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    local_path: str = "models/AI-ModelScope/stable-diffusion-v1-5"
    modelscope_id: str = "AI-ModelScope/stable-diffusion-v1-5"
    dtype: str = "float16"
    device: str = "cuda"


@dataclass
class GenerationConfig:
    width: int = 512
    height: int = 704
    num_inference_steps: int = 28
    guidance_scale: float = 7.0
    num_images: int = 1


@dataclass
class EditConfig:
    strength: float = 0.32
    strength_global: float = 0.48
    strength_local: float = 0.30
    guidance_scale: float = 6.5
    guidance_global: float = 7.5


@dataclass
class PromptConfig:
    framing: str = ""
    quality_prefix: str = ""
    negative: str = ""


@dataclass
class OutputConfig:
    dir: str = "outputs"


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 7860
    share: bool = False


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    edit: EditConfig = field(default_factory=EditConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)


def load_config(config_path: Path | None = None) -> AppConfig:
    root = Path(__file__).resolve().parent.parent
    path = config_path or (root / "config.yaml")
    raw: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    model_raw = dict(raw.get("model", {}))
    # 兼容旧字段 id → local_path
    if "id" in model_raw and "local_path" not in model_raw:
        model_raw["local_path"] = model_raw.pop("id")

    return AppConfig(
        model=ModelConfig(**{k: v for k, v in model_raw.items() if k in ModelConfig.__dataclass_fields__}),
        generation=GenerationConfig(**raw.get("generation", {})),
        edit=EditConfig(**raw.get("edit", {})),
        prompt=PromptConfig(**raw.get("prompt", {})),
        output=OutputConfig(**raw.get("output", {})),
        server=ServerConfig(**raw.get("server", {})),
        root_dir=root,
    )


def resolve_output_dir(config: AppConfig) -> Path:
    out = config.root_dir / config.output.dir
    out.mkdir(parents=True, exist_ok=True)
    return out
