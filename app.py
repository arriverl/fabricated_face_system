#!/usr/bin/env python3
"""Gradio Web UI — 捏造人脸系统"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
import gradio_client.utils as gradio_client_utils
from PIL import Image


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
from src.prompt_builder import ATTRIBUTE_TEMPLATES, FaceAttributes, diff_attributes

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
    refine_mode, edit_strength, last_image, prev_attrs,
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

    reference = None
    emphasize = None
    if refine_mode:
        if last_image is None:
            raise gr.Error("局部微调需要参考图：请先「生成人脸」得到一张底图，再勾选微调。")
        reference = last_image if isinstance(last_image, Image.Image) else last_image
        changed = diff_attributes(prev_attrs or {}, attrs)
        if changed:
            emphasize = changed
        else:
            raise gr.Error("属性与上一张相同。请修改至少一项（如眉毛、眼睛）后再微调。")

    result = gen.generate(
        attrs,
        seed=actual_seed,
        num_images=int(num_images),
        reference_image=reference,
        strength=float(edit_strength) if refine_mode else None,
        emphasize=emphasize,
    )

    mode_label = "局部微调 img2img" if result.mode == "img2img" else "文生图"
    emph_text = ", ".join(sorted(emphasize)) if emphasize else "—"
    strength_hint = ""
    if result.strength_note:
        strength_hint = f"\n\n> {result.strength_note}"
    if emphasize and "age" in emphasize:
        strength_hint += (
            "\n\n> 提示：年龄属于**全局变化**，img2img 效果有限。"
            "若仍不像老人，请**取消微调**、直接文生图重生成。"
        )
    info = (
        f"**模式**: {mode_label}"
        + (f"（strength={result.strength:.2f}）" if result.strength else "")
        + strength_hint
        + f"\n\n**强调变更**: {emph_text}\n\n"
        f"**模型**: {gen.loaded_model_id}\n\n"
        f"**Prompt**: {result.prompt}\n\n"
        f"**Seed**: {result.seed}\n\n"
        f"**保存**: {', '.join(str(p) for p in result.saved_paths)}"
    )
    new_ref = result.images[0] if result.images else last_image
    return result.images, info, new_ref, attrs.as_dict()


def build_ui() -> gr.Blocks:
    opts = lambda k: [""] + list(ATTRIBUTE_TEMPLATES[k].keys())
    ready = model_is_ready(config)
    status = "✅ 模型已就绪" if ready else "⚠️ 模型未下载，请先运行 `python scripts/download_model.py`"
    default_strength = config.edit.strength

    with gr.Blocks(title="捏造人脸系统") as demo:
        gr.Markdown(
            f"# 捏造人脸系统\n文字描述 → 人脸图像 | {status}\n\n"
            "**局部改五官**（眉眼口鼻）：先文生图 → 勾选微调 → 改动幅度 0.28–0.35。\n\n"
            "**改年龄/性别/脸型**：属于全局变化，微调效果弱；建议直接文生图重生成，或微调时把幅度调到 **0.45+**。"
        )

        last_image = gr.State(None)
        prev_attrs = gr.State({})

        with gr.Row():
            with gr.Column():
                description = gr.Textbox(
                    label="文字描述",
                    placeholder="例如：戴眼镜的温和微笑女性，头肩证件照风格",
                    lines=3,
                )
                with gr.Accordion("结构化属性（可选）", open=True):
                    gender = gr.Dropdown(opts("gender"), label="性别")
                    age = gr.Dropdown(opts("age"), label="年龄")
                    face_shape = gr.Dropdown(opts("face_shape"), label="脸型")
                    skin = gr.Dropdown(opts("skin"), label="肤色")
                    hair = gr.Dropdown(opts("hair"), label="发型")
                    eyebrows = gr.Dropdown(opts("eyebrows"), label="眉毛")
                    eyes = gr.Dropdown(opts("eyes"), label="眼睛")
                    nose = gr.Dropdown(opts("nose"), label="鼻子")
                    mouth = gr.Dropdown(opts("mouth"), label="嘴巴")
                with gr.Accordion("局部微调（img2img）", open=False):
                    refine_mode = gr.Checkbox(
                        label="基于上一张微调（保持构图，只改属性）",
                        value=False,
                    )
                    edit_strength = gr.Slider(
                        0.15, 0.55, value=default_strength, step=0.01,
                        label="改动幅度（眉眼 0.28–0.35；年龄/脸型 0.45–0.52）",
                    )
                with gr.Row():
                    seed = gr.Number(label="随机种子（-1=随机）", value=-1, precision=0)
                    num_images = gr.Slider(1, 4, value=1, step=1, label="数量")
                btn = gr.Button("生成人脸", variant="primary", interactive=ready)
            with gr.Column():
                gallery = gr.Gallery(label="结果", columns=2, height=480)
                info = gr.Markdown("")

        inputs = [
            description, gender, age, face_shape, eyes, eyebrows,
            nose, mouth, hair, skin, seed, num_images,
            refine_mode, edit_strength, last_image, prev_attrs,
        ]
        btn.click(
            generate_face,
            inputs,
            [gallery, info, last_image, prev_attrs],
        )
    return demo


if __name__ == "__main__":
    build_ui().launch(
        server_name=config.server.host,
        server_port=config.server.port,
        share=config.server.share,
    )
