from __future__ import annotations

# 全局属性：牵动整张脸结构，img2img 需要更高 strength
GLOBAL_ATTRIBUTES = frozenset({"gender", "age", "face_shape", "skin", "hair"})
# 局部属性：眉眼口鼻，较低 strength 即可
LOCAL_ATTRIBUTES = frozenset({"eyebrows", "eyes", "nose", "mouth", "description"})


def classify_edit(changed: set[str]) -> str:
    if not changed:
        return "none"
    if changed & GLOBAL_ATTRIBUTES:
        return "global"
    return "local"


def recommend_strength(changed: set[str], user_strength: float) -> tuple[float, str]:
    """
    根据变更类型推荐 strength。
    返回 (实际 strength, 说明)。
    """
    kind = classify_edit(changed)
    if kind == "none":
        return user_strength, ""

    if kind == "global":
        # 年龄/性别/脸型等：0.31 几乎看不出变化
        floor = 0.44
        if "age" in changed:
            floor = 0.48
        actual = max(user_strength, floor)
        actual = min(actual, 0.55)
        if actual > user_strength + 0.001:
            tip = (
                f"已自动将改动幅度 {user_strength:.2f} → {actual:.2f}"
                f"（{','.join(sorted(changed))} 属于全局属性，需要更大力度）"
            )
        else:
            tip = f"全局属性变更，当前 strength={actual:.2f}（建议 ≥0.45）"
        return actual, tip

    actual = max(user_strength, 0.28)
    actual = min(actual, 0.42)
    tip = "" if actual <= user_strength else f"局部微调 strength 调整为 {actual:.2f}"
    return actual, tip
