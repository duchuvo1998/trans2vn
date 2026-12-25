"""Shared text normalization, language detection, subtitle IR parsing, and register tagging."""

from .lang_detect import CODE_TO_LANG, LANG_TO_CODE, detect_lang
from .normalize import (
    normalize_chinese_opencc,
    normalize_source,
    normalize_target,
    normalize_vietnamese_nfc,
    strip_subtitle_noise,
)
from .pronoun_tagger import (
    DOMAINS,
    REGISTERS,
    annotate_dialogue_registers,
    detect_vietnamese_register,
    pack_context_window,
)
from .subtitle_parser import (
    Cue,
    MergedClause,
    merge_clauses,
    parse_ass,
    parse_bilibili_bcc,
    parse_srt,
    parse_subtitle,
    parse_ttml,
    parse_vtt,
    parse_youtube_json3,
    serialize_vtt,
    split_translated_clauses,
)

__all__ = [
    "CODE_TO_LANG",
    "LANG_TO_CODE",
    "DOMAINS",
    "REGISTERS",
    "Cue",
    "MergedClause",
    "annotate_dialogue_registers",
    "detect_lang",
    "detect_vietnamese_register",
    "merge_clauses",
    "normalize_chinese_opencc",
    "normalize_source",
    "normalize_target",
    "normalize_vietnamese_nfc",
    "pack_context_window",
    "parse_ass",
    "parse_bilibili_bcc",
    "parse_srt",
    "parse_subtitle",
    "parse_ttml",
    "parse_vtt",
    "parse_youtube_json3",
    "serialize_vtt",
    "split_translated_clauses",
    "strip_subtitle_noise",
]
