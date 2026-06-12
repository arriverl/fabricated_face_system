#!/usr/bin/env python3
"""Gradio Web UI — 捏造人脸系统"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
import gradio_client.utils as gradio_client_utils


def _patch_gradio_client_json_schema() -> None:
    """gradio_client 1.3.x: additionalProperties 为 bool 时会触发 TypeError。"""
    if getattr(gradio_client_utils, "_bool_additional_properties_patch", False):
        return
    _orig = gradio_client_utils._json_schema_to_python_type

    def _json_schema_to_python_type(schema, defs):
        if isinstance(schema, bool):
            return "Any"
        return _orig(schema, defs)

    gradio_client_utils._json_schema_to_python_type = _json_schema_to_python_type
    gradio_client_utils._bool_additional_properties_patch = True


_patch_gradio_client_json_schema()

from src.config import load_config
from src.generator import FaceGenerator, model_is_ready
from src.prompt_builder import ATTRIBUTE_TEMPLATES, FaceAttributes

config = load_config()
generator: FaceGenerator | None = None


def _get_generator() -> FaceGenerator:
    global generator
    if generator is None:
        if not model_is_ready(config):
            raise gr.Error("模型未下载。请在终端运行: python scripts/download_model.py")
        generator = FaceGenerator(config)
    return generator


def generate_face(
    description, gender, age, face_shape, eyes, eyebrows,
    nose, mouth, hair, skin, seed, num_images,
):
    if not description.strip() and not any(
        [gender, age, face_shape, eyes, eyebrows, nose, mouth, hair, skin]
    ):
        raise gr.Error("请至少输入文字描述或选择一个属性。")

    attrs = FaceAttributes(
        description=description, gender=gender, age=age, face_shape=face_shape,
        eyes=eyes, eyebrows=eyebrows, nose=nose, mouth=mouth, hair=hair, skin=skin,
    )
    gen = _get_generator()
    actual_seed = None if seed < 0 else int(seed)
    result = gen.generate(attrs, seed=actual_seed, num_images=int(num_images))

    info = (
        f"**模型**: {gen.loaded_model_id}\n\n"
        f"**Prompt**: {result.prompt}\n\n"
        f"**Seed**: {result.seed}\n\n"
        f"**保存**: {', '.join(str(p) for p in result.saved_paths)}"
    )
    return result.images, info


def build_ui() -> gr.Blocks:
    opts = lambda k: [""] + list(ATTRIBUTE_TEMPLATES[k].keys())
    ready = model_is_ready(config)
    status = "✅ 模型已就绪" if ready else "⚠️ 模型未下载，请先运行 `python scripts/download_model.py`"

    with gr.Blocks(title="捏造人脸系统") as demo:
        gr.Markdown(f"# 捏造人脸系统\n文字描述 → 人脸图像 | {status}")

        with gr.Row():
            with gr.Column():
                description = gr.Textbox(
                    label="文字描述",
                    placeholder="例如：戴眼镜的温和微笑女性，职业照风格",
                    lines=3,
                )
                with gr.Accordion("结构化属性（可选）", open=False):
                    gender = gr.Dropdown(opts("gender"), label="性别")
                    age = gr.Dropdown(opts("age"), label="年龄")
                    face_shape = gr.Dropdown(opts("face_shape"), label="脸型")
                    skin = gr.Dropdown(opts("skin"), label="肤色")
                    hair = gr.Dropdown(opts("hair"), label="发型")
                    eyebrows = gr.Dropdown(opts("eyebrows"), label="眉毛")
                    eyes = gr.Dropdown(opts("eyes"), label="眼睛")
                    nose = gr.Dropdown(opts("nose"), label="鼻子")
                    mouth = gr.Dropdown(opts("mouth"), label="嘴巴")
                with gr.Row():
                    seed = gr.Number(label="随机种子（-1=随机）", value=-1, precision=0)
                    num_images = gr.Slider(1, 4, value=1, step=1, label="数量")
                btn = gr.Button("生成人脸", variant="primary", interactive=ready)
            with gr.Column():
                gallery = gr.Gallery(label="结果", columns=2, height=480)
                info = gr.Markdown("")

        btn.click(
            generate_face,
            [description, gender, age, face_shape, eyes, eyebrows, nose, mouth, hair, skin, seed, num_images],
            [gallery, info],
        )
    return demo


if __name__ == "__main__":
    build_ui().launch(
        server_name=config.server.host,
        server_port=config.server.port,
        share=config.server.share,
    )
