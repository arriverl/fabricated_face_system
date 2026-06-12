from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .config import PromptConfig
from .edit_utils import GLOBAL_ATTRIBUTES

ATTRIBUTE_CATEGORIES = (
    "gender", "age", "face_shape", "skin", "hair",
    "eyebrows", "eyes", "nose", "mouth",
)

ATTRIBUTE_TEMPLATES: dict[str, dict[str, str]] = {
    "gender": {
        "男": "male",
        "女": "female",
        "男性": "male",
        "女性": "female",
    },
    "age": {
        "儿童": "child, young child face",
        "少年": "teenager, adolescent face",
        "青年": "young adult in twenties, youthful skin",
        "中年": "middle-aged, fine lines, mature face, visible wrinkles",
        "老年": "elderly over 70, deep wrinkles, aged skin, sagging cheeks, gray hair, old person",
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

_CLOSEUP_TERMS = (
    "脸部特写", "面部特写", "大特写", "极端特写", "五官特写",
    "close-up", "close up", "closeup", "macro", "extreme close",
)


@dataclass
class FaceAttributes:
    """结构化人脸属性。"""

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

    def as_dict(self) -> dict[str, str]:
        return {k: getattr(self, k) for k in ATTRIBUTE_CATEGORIES + ("description",)}

    @classmethod
    def from_dict(cls, data: dict) -> "FaceAttributes":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        attrs = {k: v for k, v in data.items() if k in known and k != "extra"}
        extra = data.get("extra", [])
        return cls(**attrs, extra=extra if isinstance(extra, list) else [])


def diff_attributes(prev: dict[str, str], curr: FaceAttributes) -> set[str]:
    """对比两次属性，返回发生变化的字段名。"""
    changed: set[str] = set()
    for key in ATTRIBUTE_CATEGORIES:
        old = (prev.get(key) or "").strip()
        new = (getattr(curr, key) or "").strip()
        if new and old != new:
            changed.add(key)
    old_desc = (prev.get("description") or "").strip()
    new_desc = (curr.description or "").strip()
    if new_desc and old_desc != new_desc:
        changed.add("description")
    return changed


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
    """将属性合成为 SD prompt。"""

    def __init__(self, prompt_config: PromptConfig):
        self.config = prompt_config

    def _emphasize_text(self, text: str, *, global_attr: bool) -> str:
        # 全局属性需更强文本权重才能压过原图
        repeats = 3 if global_attr else 2
        return ", ".join([text] * repeats)

    def _attribute_parts(
        self, attrs: FaceAttributes, emphasize: Optional[set[str]] = None
    ) -> list[str]:
        emphasized: list[str] = []
        normal: list[str] = []
        for category in ATTRIBUTE_CATEGORIES:
            translated = _lookup(category, getattr(attrs, category, ""))
            if not translated:
                continue
            if emphasize and category in emphasize:
                emphasized.append(
                    self._emphasize_text(
                        translated, global_attr=category in GLOBAL_ATTRIBUTES
                    )
                )
            else:
                normal.append(translated)
        return emphasized + normal

    def build(
        self,
        attrs: FaceAttributes,
        *,
        edit_mode: bool = False,
        emphasize: Optional[set[str]] = None,
    ) -> tuple[str, str]:
        attr_parts = self._attribute_parts(attrs, emphasize)
        desc = _sanitize_description(attrs.description)
        if desc:
            if emphasize and "description" in emphasize:
                attr_parts.insert(0, f"{desc}, {desc}")
            else:
                attr_parts.append(desc)
        attr_parts.extend(attrs.extra)

        if edit_mode:
            # 微调：属性放最前，构图/质量靠后（原图已锁定构图）
            parts = attr_parts[:]
            if self.config.framing:
                parts.append(self.config.framing)
            if self.config.quality_prefix:
                parts.append(self.config.quality_prefix)
        else:
            # 文生图：构图优先，避免半脸
            parts = []
            if self.config.framing:
                parts.append(self.config.framing)
            if self.config.quality_prefix:
                parts.append(self.config.quality_prefix)
            parts.extend(attr_parts)

        positive = ", ".join(p for p in parts if p)
        negative = self.config.negative
        if edit_mode and emphasize:
            negative = self._edit_negative(attrs, emphasize, negative)
        return positive, negative

    def _edit_negative(
        self, attrs: FaceAttributes, emphasize: set[str], base_negative: str
    ) -> str:
        """微调时追加与目标属性相反的描述，抑制原图特征。"""
        extra: list[str] = []
        age = (attrs.age or "").strip()
        if "age" in emphasize:
            if age == "老年":
                extra.extend(["young", "youthful", "smooth skin", "teenager", "child"])
            elif age == "青年":
                extra.extend(["elderly", "wrinkles", "old person", "aged skin"])
            elif age == "儿童":
                extra.extend(["adult", "elderly", "mature face"])
        if "gender" in emphasize:
            if attrs.gender in ("男", "男性"):
                extra.append("female")
            elif attrs.gender in ("女", "女性"):
                extra.append("male")
        if not extra:
            return base_negative
        return base_negative + ", " + ", ".join(extra)

    def build_from_text(self, text: str) -> tuple[str, str]:
        return self.build(FaceAttributes(description=text))
