from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

from .config import AppConfig, resolve_output_dir
from .prompt_builder import FaceAttributes, PromptBuilder

# 判断 diffusers 目录是否可用（避免对大目录 rglob）
_REQUIRED_WEIGHTS = (
    "unet/diffusion_pytorch_model.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
    "text_encoder/model.safetensors",
)


def resolve_model_dir(config: AppConfig) -> Path:
    path = config.root_dir / config.model.local_path
    return path


def model_is_ready(config: AppConfig) -> bool:
    model_dir = resolve_model_dir(config)
    return model_dir.is_dir() and all((model_dir / rel).is_file() for rel in _REQUIRED_WEIGHTS)


@dataclass
class GenerationResult:
    images: list[Image.Image]
    prompt: str
    negative_prompt: str
    seed: int
    saved_paths: list[Path]
    metadata_path: Optional[Path] = None


class FaceGenerator:
    """文字描述 → 人脸图像（TediGAN 思想 + SD 1.5 复现）。"""

    def __init__(self, config: AppConfig):
        self.config = config
        self.prompt_builder = PromptBuilder(config.prompt)
        self._pipe: Optional[StableDiffusionPipeline] = None
        self._loaded_from: Optional[str] = None

    def _device(self) -> str:
        if self.config.model.device == "cuda" and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _dtype(self) -> torch.dtype:
        return torch.float16 if self._device() == "cuda" else torch.float32

    def load(self) -> None:
        if self._pipe is not None:
            return

        model_dir = resolve_model_dir(config := self.config)
        if not model_is_ready(config):
            raise FileNotFoundError(
                f"模型未就绪: {model_dir}\n"
                "请先运行: python scripts/download_model.py"
            )

        dtype = self._dtype()
        pipe = StableDiffusionPipeline.from_pretrained(
            str(model_dir),
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=True,
        )

        if self._device() == "cuda":
            pipe.enable_attention_slicing()
            pipe.enable_vae_slicing()
            # 8GB 显存：组件按需上 GPU
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cpu")

        self._pipe = pipe
        self._loaded_from = str(model_dir)

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def loaded_model_id(self) -> Optional[str]:
        return self._loaded_from

    def generate(
        self,
        attrs: FaceAttributes,
        *,
        seed: Optional[int] = None,
        num_images: Optional[int] = None,
        save: bool = True,
    ) -> GenerationResult:
        self.load()
        assert self._pipe is not None

        positive, negative = self.prompt_builder.build(attrs)
        gen = self.config.generation
        n = num_images or gen.num_images
        seed = int(seed) if seed is not None else int(time.time() * 1000) % (2**31)

        generator = torch.Generator(device="cpu").manual_seed(seed)

        output = self._pipe(
            prompt=positive,
            negative_prompt=negative,
            width=gen.width,
            height=gen.height,
            num_inference_steps=gen.num_inference_steps,
            guidance_scale=gen.guidance_scale,
            num_images_per_prompt=n,
            generator=generator,
        )

        images = list(output.images)
        saved_paths: list[Path] = []
        metadata_path: Optional[Path] = None

        if save:
            out_dir = resolve_output_dir(self.config)
            ts = time.strftime("%Y%m%d_%H%M%S")
            for i, img in enumerate(images):
                path = out_dir / f"face_{ts}_seed{seed}_{i}.png"
                img.save(path)
                saved_paths.append(path)

            metadata_path = out_dir / f"face_{ts}_seed{seed}_meta.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "prompt": positive,
                        "negative_prompt": negative,
                        "seed": seed,
                        "model": self._loaded_from,
                        "attributes": attrs.__dict__,
                        "saved_paths": [str(p) for p in saved_paths],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        return GenerationResult(
            images=images,
            prompt=positive,
            negative_prompt=negative,
            seed=seed,
            saved_paths=saved_paths,
            metadata_path=metadata_path,
        )

    def generate_from_text(
        self,
        text: str,
        *,
        seed: Optional[int] = None,
        num_images: int = 1,
        save: bool = True,
    ) -> GenerationResult:
        return self.generate(
            FaceAttributes(description=text),
            seed=seed,
            num_images=num_images,
            save=save,
        )
