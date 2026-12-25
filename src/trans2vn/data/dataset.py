"""Dataset loading, quality filtering, deduplication, and temperature sampling."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .lang_detect import detect_lang
from .normalize import normalize_source, normalize_target
from .pronoun_tagger import detect_vietnamese_register


@dataclass(slots=True)
class TranslationPair:
    src_lang: str
    src: str
    tgt: str
    domain: str = "general"
    register: str = "auto"
    speaker: str = "N"
    prev: list[str] | None = None
    next_text: str | None = None


def load_pairs(
    path: str | Path,
    src_lang_filter: str | None = None,
    auto_tag_register: bool = True,
) -> list[TranslationPair]:
    """Load bilingual pairs from JSONL, CSV, or TSV with canonical normalization."""
    p = Path(path)
    suffix = p.suffix.lower()
    raw_rows: list[dict] = []

    with p.open("r", encoding="utf-8") as f:
        if suffix == ".jsonl":
            for line in f:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))
        elif suffix in (".csv", ".tsv"):
            delim = "\t" if suffix == ".tsv" else ","
            reader = csv.DictReader(f, delimiter=delim)
            raw_rows.extend(reader)
        else:
            raise ValueError(f"Unsupported dataset format: {p.suffix}")

    pairs: list[TranslationPair] = []
    for row in raw_rows:
        raw_src = str(row.get("src", "")).strip()
        raw_tgt = str(row.get("tgt", "")).strip()
        if not raw_src or not raw_tgt:
            continue

        lang = str(row.get("src_lang", "auto")).strip().lower()
        if lang in ("", "auto"):
            lang = detect_lang(raw_src)
        elif lang.startswith("zh"):
            lang = "zh"

        if src_lang_filter and lang != src_lang_filter.lower():
            continue

        norm_src = normalize_source(raw_src, lang=lang)
        norm_tgt = normalize_target(raw_tgt)
        if not norm_src or not norm_tgt:
            continue

        reg = str(row.get("reg") or row.get("register") or "").strip()
        if not reg:
            reg = (detect_vietnamese_register(norm_tgt) or "auto") if auto_tag_register else "auto"

        prev_raw = row.get("prev")
        prev_list = [normalize_source(str(x), lang=lang) for x in prev_raw] if isinstance(prev_raw, list) else None
        next_raw = row.get("next")
        next_norm = normalize_source(str(next_raw), lang=lang) if next_raw else None

        pairs.append(
            TranslationPair(
                src_lang=lang,
                src=norm_src,
                tgt=norm_tgt,
                domain=str(row.get("dom") or row.get("domain") or "general").strip(),
                register=reg,
                speaker=str(row.get("spk") or row.get("speaker") or "N").strip(),
                prev=prev_list,
                next_text=next_norm,
            )
        )
    return pairs


def deduplicate_pairs(pairs: list[TranslationPair]) -> list[TranslationPair]:
    """Fast exact-hash deduplication on normalized (src_lang, src, tgt)."""
    seen: set[bytes] = set()
    out: list[TranslationPair] = []
    for pair in pairs:
        digest = hashlib.blake2b(f"{pair.src_lang}\t{pair.src}\t{pair.tgt}".encode("utf-8"), digest_size=12).digest()
        if digest not in seen:
            seen.add(digest)
            out.append(pair)
    return out


def filter_pair_quality(
    pairs: list[TranslationPair],
    max_src_chars: int = 300,
    max_tgt_chars: int = 350,
    max_ratio: float = 4.5,
) -> list[TranslationPair]:
    """Filter extreme lengths and broken src/tgt length ratios."""
    out: list[TranslationPair] = []
    for pair in pairs:
        sl = len(pair.src)
        tl = len(pair.tgt)
        if sl == 0 or tl == 0 or sl > max_src_chars or tl > max_tgt_chars:
            continue
        # CJK sentences are much shorter in characters than Vietnamese words
        eff_sl = sl * 2.5 if pair.src_lang in ("ja", "zh") else float(sl)
        ratio = max(eff_sl / tl, tl / eff_sl)
        if ratio > max_ratio:
            continue
        out.append(pair)
    return out


def compute_temperature_sampling_weights(pairs: list[TranslationPair], alpha: float = 0.4) -> dict[str, float]:
    """Compute language temperature sampling probabilities p_l proportional to |D_l|^alpha."""
    counts = Counter(p.src_lang for p in pairs)
    if not counts:
        return {}
    powered = {lang: cnt**alpha for lang, cnt in counts.items()}
    total = sum(powered.values())
    return {lang: val / total for lang, val in powered.items()}
