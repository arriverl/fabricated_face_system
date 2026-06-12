from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional

import torch
from diffusers import (
    AutoencoderKL,
    DPMSolverMultistepScheduler,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from .config import AppConfig, resolve_output_dir
from .edit_utils import classify_edit, recommend_strength
from .prompt_builder import FaceAttributes, PromptBuilder

_REQUIRED_WEIGHTS = (
    "unet/diffusion_pytorch_model.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
    "text_encoder/model.safetensors",
)


def resolve_model_dir(config: AppConfig) -> Path:
    return config.root_dir / config.model.local_path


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
    mode: Literal["txt2img", "img2img"] = "txt2img"
    strength: Optional[float] = None
    strength_note: str = ""
    metadata_path: Optional[Path] = None


class FaceGenerator:
    """文字描述 → 人脸；支持 img2img 局部微调。"""

    def __init__(self, config: AppConfig, on_progress: Optional[Callable[[str], None]] = None):
        self.config = config
        self.prompt_builder = PromptBuilder(config.prompt)
        self._on_progress = on_progress or (lambda msg: None)
        self._pipe: Optional[StableDiffusionPipeline] = None
        self._img2img_pipe: Optional[StableDiffusionImg2ImgPipeline] = None
        self._loaded_from: Optional[str] = None

    def _log(self, msg: str) -> None:
        self._on_progress(msg)

    def _device(self) -> str:
        if self.config.model.device == "cuda" and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _dtype(self) -> torch.dtype:
        return torch.float16 if self._device() == "cuda" else torch.float32

    def _apply_offload(self, pipe) -> None:
        if self._device() == "cuda":
            pipe.enable_attention_slicing()
            pipe.enable_vae_slicing()
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cpu")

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
        local = {"local_files_only": True}
        weight_kw = {**local, "use_safetensors": True, "low_cpu_mem_usage": True}

        self._log("加载 tokenizer...")
        tokenizer = CLIPTokenizer.from_pretrained(str(model_dir), subfolder="tokenizer", **local)

        self._log("加载 text_encoder (~0.5GB)...")
        text_encoder = CLIPTextModel.from_pretrained(
            str(model_dir), subfolder="text_encoder", torch_dtype=dtype, **weight_kw
        )

        self._log("加载 vae (~0.3GB)...")
        vae = AutoencoderKL.from_pretrained(
            str(model_dir), subfolder="vae", torch_dtype=dtype, **weight_kw
        )

        self._log("加载 unet (~3.4GB，首次较慢，请稍候)...")
        unet = UNet2DConditionModel.from_pretrained(
            str(model_dir), subfolder="unet", torch_dtype=dtype, **weight_kw
        )

        self._log("加载 scheduler...")
        scheduler = DPMSolverMultistepScheduler.from_pretrained(
            str(model_dir), subfolder="scheduler", **local
        )

        self._log("组装 pipeline...")
        pipe = StableDiffusionPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
        )
        pipe.scheduler.config.use_karras_sigmas = True
        self._apply_offload(pipe)

        self._pipe = pipe
        self._loaded_from = str(model_dir)
        self._log("模型加载完成")

    def _get_img2img(self) -> StableDiffusionImg2ImgPipeline:
        self.load()
        assert self._pipe is not None
        if self._img2img_pipe is None:
            self._log("初始化 img2img 管线...")
            self._img2img_pipe = StableDiffusionImg2ImgPipeline(**self._pipe.components)
            self._apply_offload(self._img2img_pipe)
        return self._img2img_pipe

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
        reference_image: Optional[Image.Image] = None,
        strength: Optional[float] = None,
        emphasize: Optional[set[str]] = None,
    ) -> GenerationResult:
        self.load()
        assert self._pipe is not None

        edit_mode = reference_image is not None
        positive, negative = self.prompt_builder.build(
            attrs, edit_mode=edit_mode, emphasize=emphasize
        )
        gen = self.config.generation
        n = num_images or gen.num_images
        seed = int(seed) if seed is not None else int(time.time() * 1000) % (2**31)
        generator = torch.Generator(device="cpu").manual_seed(seed)

        strength_note = ""
        if edit_mode:
            pipe = self._get_img2img()
            base_s = strength if strength is not None else self.config.edit.strength
            if emphasize:
                s, strength_note = recommend_strength(emphasize, base_s)
            else:
                s = base_s
            is_global = bool(emphasize and classify_edit(emphasize) == "global")
            cfg = self.config.edit.guidance_global if is_global else self.config.edit.guidance_scale
            steps = max(gen.num_inference_steps, 35) if is_global else gen.num_inference_steps
            ref = reference_image.convert("RGB").resize((gen.width, gen.height), Image.Resampling.LANCZOS)
            self._log(
                f"局部微调 img2img（strength={s:.2f}, steps={steps}, 强调: {emphasize or '全部'}）..."
            )
            if strength_note:
                self._log(strength_note)
            output = pipe(
                prompt=positive,
                negative_prompt=negative,
                image=ref,
                strength=s,
                num_inference_steps=steps,
                guidance_scale=cfg,
                num_images_per_prompt=n,
                generator=generator,
            )
            mode = "img2img"
            used_strength = s
        else:
            strength_note = ""
            self._log(f"文生图 ({gen.num_inference_steps} 步)...")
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
            mode = "txt2img"
            used_strength = None

        images = list(output.images)
        saved_paths: list[Path] = []
        metadata_path: Optional[Path] = None

        if save:
            out_dir = resolve_output_dir(self.config)
            ts = time.strftime("%Y%m%d_%H%M%S")
            tag = f"edit{int(used_strength * 100)}" if edit_mode and used_strength else "gen"
            for i, img in enumerate(images):
                path = out_dir / f"face_{ts}_{tag}_seed{seed}_{i}.png"
                img.save(path)
                saved_paths.append(path)

            metadata_path = out_dir / f"face_{ts}_seed{seed}_meta.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "prompt": positive,
                        "negative_prompt": negative,
                        "seed": seed,
                        "mode": mode,
                        "strength": used_strength,
                        "strength_note": strength_note,
                        "emphasize": sorted(emphasize) if emphasize else [],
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
            mode=mode,
            strength=used_strength,
            strength_note=strength_note,
            metadata_path=metadata_path,
        )

    def generate_from_text(
        self,
        text: str,
        *,
        seed: Optional[int] = None,
        num_images: int = 1,
        save: bool = True,
        reference_image: Optional[Image.Image] = None,
        strength: Optional[float] = None,
    ) -> GenerationResult:
        return self.generate(
            FaceAttributes(description=text),
            seed=seed,
            num_images=num_images,
            save=save,
            reference_image=reference_image,
            strength=strength,
        )
