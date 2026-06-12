from __future__ import annotations

"""
Phase 2 预留：局部五官微调模块。

计划对接：
- StyleCLIP（文字驱动 StyleGAN 潜空间编辑）
- TediGAN instance-level optimization
- InstructPix2Pix / ControlNet 局部编辑
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from PIL import Image


class FaceRegion(str, Enum):
    FACE_SHAPE = "face_shape"
    EYEBROWS = "eyebrows"
    EYES = "eyes"
    NOSE = "nose"
    MOUTH = "mouth"


@dataclass
class EditRequest:
    source_image: Image.Image
    region: FaceRegion
    instruction: str
    strength: float = 0.5


class FaceAttributeEditor:
    """局部属性编辑器（Phase 2 实现）。"""

    def __init__(self):
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    def edit(self, request: EditRequest) -> Image.Image:
        raise NotImplementedError(
            "局部微调功能将在 Phase 2 实现。"
            f" 请求编辑区域: {request.region.value}, 指令: {request.instruction}"
        )
