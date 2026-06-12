from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .config import PromptConfig


# 结构化属性 → 英文片段（为后续局部微调预留接口）
ATTRIBUTE_TEMPLATES: dict[str, dict[str, str]] = {
    "gender": {
        "男": "male",
        "女": "female",
        "男性": "male",
        "女性": "female",
    },
    "age": {
        "儿童": "child",
        "少年": "teenager",
        "青年": "young adult",
        "中年": "middle-aged",
        "老年": "elderly",
    },
    "face_shape": {
        "圆脸": "round face",
        "方脸": "square face",
        "长脸": "long face",
        "鹅蛋脸": "oval face",
        "心形脸": "heart-shaped face",
    },
    "eyes": {
        "大眼睛": "large eyes",
        "小眼睛": "small eyes",
        "双眼皮": "double eyelids",
        "单眼皮": "monolid eyes",
        "深邃眼": "deep-set eyes",
    },
    "eyebrows": {
        "浓眉": "thick eyebrows",
        "细眉": "thin eyebrows",
        "弯眉": "arched eyebrows",
        "直眉": "straight eyebrows",
    },
    "nose": {
        "高鼻梁": "high nose bridge",
        "塌鼻梁": "flat nose bridge",
        "鹰钩鼻": "hooked nose",
        "小巧鼻": "small nose",
    },
    "mouth": {
        "厚唇": "full lips",
        "薄唇": "thin lips",
        "微笑": "slight smile",
        "大嘴": "wide mouth",
    },
    "hair": {
        "黑发": "black hair",
        "金发": "blonde hair",
        "棕发": "brown hair",
        "短发": "short hair",
        "长发": "long hair",
        "卷发": "curly hair",
        "直发": "straight hair",
    },
    "skin": {
        "白皙": "fair skin",
        "小麦色": "tan skin",
        "深色": "dark skin",
    },
}


@dataclass
class FaceAttributes:
    """结构化人脸属性（Phase 2 微调将基于此）。"""

    description: str = ""
    gender: str = ""
    age: str = ""
    face_shape: str = ""
    eyes: str = ""
    eyebrows: str = ""
    nose: str = ""
    mouth: str = ""
    hair: str = ""
    skin: str = ""
    extra: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "FaceAttributes":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        attrs = {k: v for k, v in data.items() if k in known and k != "extra"}
        extra = data.get("extra", [])
        return cls(**attrs, extra=extra if isinstance(extra, list) else [])


# 易诱发局部裁切/特写的描述，自动剔除后由 framing 统一控制构图
_CLOSEUP_TERMS = (
    "脸部特写", "面部特写", "大特写", "极端特写", "五官特写",
    "close-up", "close up", "closeup", "macro", "extreme close",
)


def _sanitize_description(text: str) -> str:
    result = text
    for term in _CLOSEUP_TERMS:
        result = result.replace(term, "")
    return " ".join(result.split())


def _lookup(category: str, value: str) -> str:
    if not value:
        return ""
    table = ATTRIBUTE_TEMPLATES.get(category, {})
    return table.get(value.strip(), value.strip())


class PromptBuilder:
    """将中文/英文描述与结构化属性合成为 SD prompt。"""

    def __init__(self, prompt_config: PromptConfig):
        self.config = prompt_config

    def build(self, attrs: FaceAttributes) -> tuple[str, str]:
        parts: list[str] = []

        # 构图约束优先，降低只生成局部五官的概率
        if self.config.framing:
            parts.append(self.config.framing)
        if self.config.quality_prefix:
            parts.append(self.config.quality_prefix)

        for category in (
            "gender", "age", "face_shape", "skin", "hair",
            "eyebrows", "eyes", "nose", "mouth",
        ):
            value = getattr(attrs, category, "")
            translated = _lookup(category, value)
            if translated:
                parts.append(translated)

        desc = _sanitize_description(attrs.description)
        if desc:
            parts.append(desc)

        parts.extend(attrs.extra)

        positive = ", ".join(p for p in parts if p)
        negative = self.config.negative
        return positive, negative

    def build_from_text(self, text: str) -> tuple[str, str]:
        return self.build(FaceAttributes(description=text))
