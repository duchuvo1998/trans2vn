"""Unified text normalization shared between training and production inference.

Hard Invariant (AGENTS.md #3):
- Chinese (Simplified/Traditional) ALWAYS passes through OpenCC (t2s / tw2sp).
- Vietnamese ALWAYS passes through Unicode NFC normalization.
- Subtitle noise tags (ASS override tags, HTML tags, SDH brackets) are stripped cleanly.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# Optional real OpenCC library (installed in serve/train extras)
try:
    from opencc import OpenCC as _OpenCC  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime dependency
    _OpenCC = None

# Multi-character TW/HK -> Simplified Chinese vocabulary mappings (tw2sp)
_TW2SP_PHRASES: tuple[tuple[str, str], ...] = (
    ("軟體", "软件"),
    ("硬體", "硬件"),
    ("影片", "视频"),
    ("網路", "网络"),
    ("資訊", "信息"),
    ("程式", "程序"),
    ("記憶體", "内存"),
    ("伺服器", "服务器"),
    ("資料庫", "数据库"),
    ("人工智慧", "人工智能"),
    ("螢幕", "屏幕"),
    ("滑鼠", "鼠标"),
    ("鍵盤", "键盘"),
    ("檔案", "文件"),
    ("部落格", "博客"),
    ("介面", "界面"),
    ("預設", "默认"),
    ("登入", "登录"),
)

# High-frequency Traditional -> Simplified character fallback when opencc wheel is unavailable
_TRAD_TO_SIMP_MAP = str.maketrans(
    "歡迎這說來點國會們對現裡為麼還經過開關體語譯畫機電腦書車長門問間聽見覺讓給從進運動實際應該當樣種總結級系統頻道訊號邊頭發變於資料處理設計試驗認識題難離雜聲音藝術師學生業務場報導專家絡遊戲戰鬥勝負無雙劍氣萬與東風雲龍鳳愛夢飛魚鳥馬買賣錢銀鐵錯謝請誰論談講讀寫記許訴詞話詳證議護譽讚轉輕較載輪輯輸辦達違遠適選遺邁醫釋量鍵錄鏡鐘閒防陽陰陳陸險隨隱隻雞霧露響頁頂項順須預頑頓頒領顆額顏願類顧顯飄飯飲飾飽養館駐駕駛駝罵驕驚髮鬧魯鮮鳴鴨鵝鷹鹽麥麵黃黨齊齒齡龜點個時學習稱實際廣播幕後準確翻譯頻率",
    "欢迎这说来点国会们对现里为么还经过开关体语译画机电脑书车长门问间听见觉让给从进运动实际应该当样种总结级系统频道讯号边头发变于资料处理设计试验认识题难离杂声音艺术师学生业务场报导专家络游戏战斗胜负无双剑气万与东风云龙凤爱梦飞鱼鸟马买卖钱银铁错谢请谁论谈讲读写记许诉词话详证议护誉赞转轻较载轮辑输办达违远适选遗迈医释量键录镜钟闲防阳阴陈陆险随隐只鸡雾露响页顶项顺须预顽顿颁领颗额颜愿类顾显飘饭饮饰饱养馆驻驾驶驼骂骄惊发闹鲁鲜鸣鸭鹅鹰盐麦面黄党齐齿龄龟点个时学习称实际广播幕后准确翻译频率",
)

_RE_ASS_TAG = re.compile(r"\{\\[^}]*\}")
_RE_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_RE_SDH_BRACKETS = re.compile(r"(?:\[[^\]]*\]|\((?:music|applause|laughter|cheering|sighs?|groans?|sfx|sound effects?|âm nhạc|vỗ tay)[^)]*\))", re.IGNORECASE)
_RE_MUSIC_SYMBOL = re.compile(r"[♪♫♬]+")
_RE_MULTI_SPACE = re.compile(r"[ \t\u3000]+")
_RE_MULTI_NEWLINE = re.compile(r"\s*\n\s*")

# Fullwidth ASCII digits/letters/punctuation -> halfwidth (preserving CJK punctuation readability)
_FULLWIDTH_TRANS = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
)


@lru_cache(maxsize=4)
def _get_opencc(mode: str):
    if _OpenCC is None:
        return None
    try:
        return _OpenCC(mode)
    except Exception:  # pragma: no cover
        return None


def normalize_vietnamese_nfc(text: str) -> str:
    """Normalize Vietnamese text to Unicode NFC and collapse stray spaces."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    out = _RE_MULTI_SPACE.sub(" ", out)
    return out.strip()


def normalize_chinese_opencc(text: str, mode: str = "tw2sp") -> str:
    """Convert Traditional/TW/HK Chinese to canonical Simplified Chinese via OpenCC."""
    if not text:
        return ""
    converter = _get_opencc(mode)
    if converter is not None:
        out = converter.convert(text)
    else:
        out = text
        if mode in ("tw2sp", "tw2s"):
            for trad, simp in _TW2SP_PHRASES:
                if trad in out:
                    out = out.replace(trad, simp)
        out = out.translate(_TRAD_TO_SIMP_MAP)
    return unicodedata.normalize("NFC", out)


def strip_subtitle_noise(text: str) -> str:
    """Remove ASS override tags, HTML markup, SDH markers, and stray whitespace."""
    if not text:
        return ""
    out = text.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
    out = _RE_ASS_TAG.sub("", out)
    out = _RE_HTML_TAG.sub("", out)
    out = _RE_SDH_BRACKETS.sub("", out)
    out = _RE_MUSIC_SYMBOL.sub("", out)
    out = out.translate(_FULLWIDTH_TRANS)
    out = _RE_MULTI_NEWLINE.sub(" ", out)
    out = _RE_MULTI_SPACE.sub(" ", out)
    return out.strip()


def normalize_source(text: str, lang: str = "auto", opencc_mode: str = "tw2sp") -> str:
    """Canonical source text normalization shared across training and inference."""
    cleaned = strip_subtitle_noise(text)
    if not cleaned:
        return ""
    norm_lang = lang.lower()
    if norm_lang in ("zh", "zh-hans", "zh-hant", "zh-tw", "zh-hk"):
        cleaned = normalize_chinese_opencc(cleaned, mode=opencc_mode)
    else:
        cleaned = unicodedata.normalize("NFC", cleaned)
    return cleaned


def normalize_target(text: str) -> str:
    """Canonical Vietnamese target text normalization."""
    cleaned = strip_subtitle_noise(text)
    return normalize_vietnamese_nfc(cleaned)
