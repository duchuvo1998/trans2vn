"""Vietnamese pronoun/register auto-tagging and sliding-window context packing.

Solves robotic 'Google Translate' tone and pronoun drift by:
1. Auto-tagging Vietnamese target sentences into register control tokens (<reg:...>).
2. Inheriting register across adjacent dialogue turns + applying Tag Dropout (<reg:auto>).
3. Packing sliding-window context (<dom:...><reg:...><spk:...><prev>...<cur>...<next>...).
"""

from __future__ import annotations

import random
import re

DOMAINS: tuple[str, ...] = (
    "general",
    "vlog",
    "tech",
    "news",
    "movie",
    "anime",
    "game",
    "wuxia",
)

REGISTERS: tuple[str, ...] = (
    "auto",
    "minh-ban",
    "toi-ban",
    "anh-em",
    "em-anh",
    "tao-may",
    "to-cau",
    "ta-nguoi",
)

# Ordered from most specific/stylized to general
_REGISTER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ta-nguoi",
        re.compile(
            r"\b(?:tại hạ|các hạ|bổn tọa|bản tọa|đạo hữu|huynh đài|sư phụ|đồ nhi|nhị vị|tiểu tử|lão phu|ngươi)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tao-may",
        re.compile(r"\b(?:tao|mày|bọn mày|tụi mày|đéo|vãi)\b", re.IGNORECASE),
    ),
    (
        "to-cau",
        re.compile(r"\b(?:tớ|cậu|bọn tớ|các cậu)\b", re.IGNORECASE),
    ),
    (
        "anh-em",
        re.compile(r"\b(?:anh yêu em|anh bảo em|anh nói em|em ơi|anh sẽ|anh đang|em đang làm gì đấy)\b", re.IGNORECASE),
    ),
    (
        "em-anh",
        re.compile(r"\b(?:em cảm ơn anh|em chào anh|anh ơi|em xin lỗi anh|em hiểu rồi anh)\b", re.IGNORECASE),
    ),
    (
        "minh-ban",
        re.compile(r"\b(?:mình|bọn mình|tụi mình|cả nhà|mọi người ơi|các bạn ơi|nha|nhé|nè)\b", re.IGNORECASE),
    ),
    (
        "toi-ban",
        re.compile(r"\b(?:tôi|chúng tôi|quý vị|anh chị|các bạn|ạ|xin cảm ơn|trân trọng)\b", re.IGNORECASE),
    ),
)

_RE_SENIOR_PRONOUN = re.compile(r"\banh\b", re.IGNORECASE)
_RE_JUNIOR_PRONOUN = re.compile(r"\bem\b", re.IGNORECASE)


def detect_vietnamese_register(vi_text: str) -> str | None:
    """Detect Vietnamese pronoun/register style from a Vietnamese target sentence."""
    if not vi_text:
        return None
    for reg, pattern in _REGISTER_PATTERNS:
        if pattern.search(vi_text):
            return reg
    # Fallback heuristic for senior/junior pronoun pair order ("anh" vs "em")
    senior_match = _RE_SENIOR_PRONOUN.search(vi_text)
    junior_match = _RE_JUNIOR_PRONOUN.search(vi_text)
    if senior_match and junior_match:
        return "anh-em" if senior_match.start() < junior_match.start() else "em-anh"
    return None


def annotate_dialogue_registers(
    vi_sentences: list[str],
    default_register: str = "auto",
    inherit_window: int = 3,
    dropout_rate: float = 0.25,
    seed: int | None = None,
) -> list[str]:
    """Auto-tag a sequence of Vietnamese dialogue lines with register control tokens.

    - Sentences without explicit pronouns inherit the nearest recent register within `inherit_window`.
    - `dropout_rate` randomly replaces explicit tags with 'auto' so the model also learns
      to infer pronouns purely from <prev> context when users do not pick a manual preset.
    """
    rng = random.Random(seed)
    tags: list[str] = []
    last_reg: str | None = None
    steps_since_reg = inherit_window + 1

    for sent in vi_sentences:
        detected = detect_vietnamese_register(sent)
        if detected is not None:
            reg = detected
            last_reg = detected
            steps_since_reg = 0
        elif last_reg is not None and steps_since_reg < inherit_window:
            reg = last_reg
            steps_since_reg += 1
        else:
            reg = default_register
            steps_since_reg += 1

        if dropout_rate > 0.0 and reg != "auto" and rng.random() < dropout_rate:
            reg = "auto"
        tags.append(reg)

    return tags


def pack_context_window(
    cur_text: str,
    prev_texts: list[str] | None = None,
    next_text: str | None = None,
    domain: str = "general",
    register: str = "auto",
    speaker: str = "N",
    glossary: list[tuple[str, str]] | None = None,
    max_prev: int = 3,
) -> str:
    """Format sliding-window context input for Context-Aware DESD Encoder.

    Example:
      <dom:anime> <reg:anh-em> <spk:A> <term> Sensei=Thầy <prev> c1 | c2 <cur> c3 <next> c4
    """
    dom = domain if domain in DOMAINS else "general"
    reg = register if register in REGISTERS else "auto"
    spk = speaker if speaker in ("A", "B", "N") else "N"

    parts: list[str] = [f"<dom:{dom}>", f"<reg:{reg}>"]
    if spk != "N":
        parts.append(f"<spk:{spk}>")

    if glossary:
        matched = [f"{src}={tgt}" for src, tgt in glossary if src and tgt and src in cur_text]
        if matched:
            parts.append("<term>")
            parts.append(" ; ".join(matched[:6]))

    if prev_texts:
        trimmed_prev = [p.strip() for p in prev_texts[-max_prev:] if p and p.strip()]
        if trimmed_prev:
            parts.append("<prev>")
            parts.append(" | ".join(trimmed_prev))

    parts.append("<cur>")
    parts.append(cur_text.strip())

    if next_text and next_text.strip():
        parts.append("<next>")
        parts.append(next_text.strip())

    return " ".join(parts)
