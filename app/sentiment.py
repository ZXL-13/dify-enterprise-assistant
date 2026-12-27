"""轻量情感分析：词典 + 否定翻转，用于给每条消息打情感标签、做服务台统计。"""
from __future__ import annotations

POSITIVE = {"满意": 0.6, "谢谢": 0.5, "感谢": 0.6, "不错": 0.5, "好用": 0.5, "方便": 0.4, "赞": 0.5, "开心": 0.6, "解决了": 0.5}
NEGATIVE = {"失望": -0.7, "投诉": -0.8, "生气": -0.8, "无语": -0.6, "垃圾": -0.9, "太差": -0.9, "慢": -0.4, "烦": -0.5,
            "着急": -0.5, "急": -0.4, "崩了": -0.5, "蓝屏": -0.5, "连不上": -0.5, "打不开": -0.5, "坏了": -0.6}
NEGATIONS = ("不太", "不是很", "并没有", "不", "没", "别", "未")
LEXICON = {**POSITIVE, **NEGATIVE}
_TERMS = sorted(LEXICON, key=len, reverse=True)


def analyze(text: str) -> tuple[str, float]:
    """返回 (label, score)：label ∈ positive/neutral/negative。"""
    text = text or ""
    used: list[tuple[int, int]] = []
    total = 0.0
    for term in _TERMS:
        start = 0
        while True:
            idx = text.find(term, start)
            if idx < 0:
                break
            end = idx + len(term)
            if not any(a < end and idx < b for a, b in used):
                used.append((idx, end))
                w = LEXICON[term]
                prefix = text[max(0, idx - 3):idx]
                if any(prefix.endswith(neg) for neg in NEGATIONS):
                    w = -w * 0.8
                total += w
            start = end
    score = round(max(-1.0, min(1.0, total)), 3)
    if score <= -0.25:
        return "negative", score
    if score >= 0.2:
        return "positive", score
    return "neutral", score