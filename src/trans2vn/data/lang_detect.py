"""Ultra-fast (< 0.05 ms) Unicode-range language detector for EN / JA / ZH."""

from __future__ import annotations

LANG_TO_CODE: dict[str, int] = {
    "auto": 0,
    "en": 1,
    "ja": 2,
    "zh": 3,
}

CODE_TO_LANG: dict[int, str] = {
    0: "auto",
    1: "en",
    2: "ja",
    3: "zh",
}


def detect_lang(text: str, default: str = "en") -> str:
    """Detect whether a subtitle string is English ('en'), Japanese ('ja'), or Chinese ('zh').

    Pure Unicode codepoint scan:
    - Any Hiragana (U+3040..309F), Katakana (U+30A0..30FF), or Halfwidth Katakana (U+FF66..FF9F) -> 'ja'
    - CJK Unified Ideographs (U+4E00..9FFF, Ext A U+3400..4DBF) without Kana -> 'zh'
    - Otherwise -> 'en' (or `default` when empty)
    """
    if not text:
        return default

    cjk_count = 0
    latin_count = 0

    for ch in text:
        cp = ord(ch)
        # Hiragana, Katakana, Katakana Phonetic Extensions, Halfwidth Katakana
        if (0x3040 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF) or (0xFF66 <= cp <= 0xFF9F):
            return "ja"
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
            cjk_count += 1
        elif (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A):
            latin_count += 1

    if cjk_count > 0 and cjk_count >= latin_count * 0.25:
        return "zh"
    if latin_count > 0:
        return "en"
    return default
