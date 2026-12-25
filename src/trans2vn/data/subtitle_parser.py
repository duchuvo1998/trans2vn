"""Canonical Caption IR parsers (VTT, SRT, YouTube json3, Bilibili bcc, TTML, ASS)
and Clause Merging for natural Vietnamese translation preserving exact timestamps.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from .normalize import strip_subtitle_noise

_RE_VTT_TS = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_RE_HLS_TS_MAP = re.compile(
    r"X-TIMESTAMP-MAP\s*=\s*.*?(?:LOCAL:(\d{2}:\d{2}:\d{2}\.\d{3})).*?(?:MPEGTS:(\d+))|"
    r"X-TIMESTAMP-MAP\s*=\s*.*?(?:MPEGTS:(\d+)).*?(?:LOCAL:(\d{2}:\d{2}:\d{2}\.\d{3}))",
    re.IGNORECASE,
)
_RE_ASS_TIME = re.compile(r"(\d+):(\d{2}):(\d{2})\.(\d{2,3})")
_RE_SPEAKER_DASH = re.compile(r"^\s*[-–—]\s*")
_SENTENCE_END_CHARS = (".", "?", "!", "。", "？", "！", "…", '"', "'", "」", "』", "”")


@dataclass(slots=True)
class Cue:
    """Canonical Caption IR cue aligned with contracts/caption_ir.schema.json."""

    id: int
    start_ms: int
    end_ms: int
    text: str
    is_rolling: bool = False
    speaker: str = "N"

    def to_ir_dict(self) -> dict:
        return {
            "id": self.id,
            "startMs": self.start_ms,
            "endMs": self.end_ms,
            "text": self.text,
            "isRolling": self.is_rolling,
            "speaker": self.speaker,
        }


@dataclass(slots=True)
class MergedClause:
    """One or more fragmented cues merged into a complete clause for fluent translation."""

    cue_ids: list[int]
    weights: list[int]
    text: str
    speaker: str = "N"
    start_ms: int = 0
    end_ms: int = 0
    raw_texts: list[str] = field(default_factory=list)


def _hms_to_ms(h: str | None, m: str, s: str, ms: str) -> int:
    hours = int(h) if h else 0
    return ((hours * 3600) + (int(m) * 60) + int(s)) * 1000 + int(ms.ljust(3, "0")[:3])


def _parse_local_ts_ms(ts: str) -> int:
    h, m, rest = ts.split(":")
    s, ms = rest.split(".")
    return _hms_to_ms(h, m, s, ms)


def _format_vtt_ms(ms: int) -> str:
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _detect_speaker(raw_text: str, toggle_state: list[str]) -> tuple[str, str]:
    if _RE_SPEAKER_DASH.match(raw_text):
        toggle_state[0] = "B" if toggle_state[0] == "A" else "A"
        return toggle_state[0], _RE_SPEAKER_DASH.sub("", raw_text, count=1).strip()
    return "N", raw_text


def parse_vtt(content: str, hls_base_mpegts: int | None = None) -> list[Cue]:
    """Parse WebVTT (including HLS X-TIMESTAMP-MAP offset) into Canonical Cues."""
    if not content:
        return []
    text = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")

    offset_ms = 0
    if hls_base_mpegts is not None:
        m_map = _RE_HLS_TS_MAP.search(text)
        if m_map:
            local_str = m_map.group(1) or m_map.group(4)
            mpegts_str = m_map.group(2) or m_map.group(3)
            if local_str and mpegts_str:
                local_ms = _parse_local_ts_ms(local_str)
                mpegts_ms = int(round((int(mpegts_str) - hls_base_mpegts) / 90.0))
                offset_ms = mpegts_ms - local_ms

    cues: list[Cue] = []
    blocks = re.split(r"\n{2,}", text)
    speaker_toggle = ["B"]
    cue_id = 0

    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        first = lines[0].upper()
        if first.startswith(("WEBVTT", "NOTE", "STYLE", "REGION", "X-TIMESTAMP-MAP")):
            continue

        ts_idx = -1
        ts_match = None
        for idx, line in enumerate(lines[:2]):
            m = _RE_VTT_TS.search(line)
            if m:
                ts_idx = idx
                ts_match = m
                break
        if ts_match is None:
            continue

        start_ms = max(0, _hms_to_ms(ts_match.group(1), ts_match.group(2), ts_match.group(3), ts_match.group(4)) + offset_ms)
        end_ms = max(start_ms, _hms_to_ms(ts_match.group(5), ts_match.group(6), ts_match.group(7), ts_match.group(8)) + offset_ms)
        body = " ".join(lines[ts_idx + 1 :])
        spk, body = _detect_speaker(body, speaker_toggle)
        cleaned = strip_subtitle_noise(body)
        if cleaned:
            cues.append(Cue(id=cue_id, start_ms=start_ms, end_ms=end_ms, text=cleaned, speaker=spk))
            cue_id += 1
    return cues


def parse_srt(content: str) -> list[Cue]:
    """Parse SubRip (.srt) into Canonical Cues."""
    return parse_vtt(content)


def parse_youtube_json3(payload: str | dict) -> list[Cue]:
    """Parse YouTube timedtext json3 format and deduplicate overlapping rolling ASR cues."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    events = data.get("events", []) if isinstance(data, dict) else []

    raw_cues: list[Cue] = []
    cue_id = 0
    for ev in events:
        segs = ev.get("segs")
        if not segs:
            continue
        joined = "".join(str(seg.get("utf8", "")) for seg in segs)
        cleaned = strip_subtitle_noise(joined)
        if not cleaned:
            continue
        start_ms = int(ev.get("tStartMs", 0))
        dur_ms = int(ev.get("dDurationMs", 2500))
        end_ms = max(start_ms, start_ms + dur_ms)
        is_rolling = bool(ev.get("aAppend") or ev.get("wWinId") is not None)
        raw_cues.append(Cue(id=cue_id, start_ms=start_ms, end_ms=end_ms, text=cleaned, is_rolling=is_rolling))
        cue_id += 1

    # Deduplicate overlapping YouTube rolling auto-ASR prefixes/duplicates
    deduped: list[Cue] = []
    for cue in raw_cues:
        if deduped:
            prev = deduped[-1]
            # Exact duplicate within overlapping window
            if cue.text == prev.text and cue.start_ms <= prev.end_ms + 300:
                prev.end_ms = max(prev.end_ms, cue.end_ms)
                continue
            # Rolling prefix overlap: strip already-emitted prefix from next cue
            if cue.is_rolling and cue.text.startswith(prev.text) and len(cue.text) > len(prev.text):
                tail = cue.text[len(prev.text) :].strip()
                if tail:
                    cue = Cue(
                        id=cue.id,
                        start_ms=cue.start_ms,
                        end_ms=cue.end_ms,
                        text=tail,
                        is_rolling=True,
                        speaker=cue.speaker,
                    )
                else:
                    continue
        deduped.append(cue)

    for idx, cue in enumerate(deduped):
        cue.id = idx
    return deduped


def parse_bilibili_bcc(payload: str | dict) -> list[Cue]:
    """Parse Bilibili BCC JSON subtitle format."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    body = data.get("body", []) if isinstance(data, dict) else []
    cues: list[Cue] = []
    for idx, item in enumerate(body):
        cleaned = strip_subtitle_noise(str(item.get("content", "")))
        if not cleaned:
            continue
        start_ms = int(round(float(item.get("from", 0.0)) * 1000))
        end_ms = max(start_ms, int(round(float(item.get("to", 0.0)) * 1000)))
        cues.append(Cue(id=idx, start_ms=start_ms, end_ms=end_ms, text=cleaned))
    for i, c in enumerate(cues):
        c.id = i
    return cues


def _parse_ttml_time(val: str, tick_rate: float) -> int:
    val = val.strip()
    if val.endswith("t"):
        return int(round((float(val[:-1]) / tick_rate) * 1000))
    if val.endswith("ms"):
        return int(round(float(val[:-2])))
    if val.endswith("s"):
        return int(round(float(val[:-1]) * 1000))
    m = _RE_VTT_TS.match(f"{val} --> {val}")
    if m:
        return _hms_to_ms(m.group(1), m.group(2), m.group(3), m.group(4))
    parts = val.split(":")
    if len(parts) == 3:
        sec_part = parts[2].replace(",", ".")
        return int(round((int(parts[0]) * 3600 + int(parts[1]) * 60 + float(sec_part)) * 1000))
    return 0


def parse_ttml(content: str) -> list[Cue]:
    """Parse TTML/DFXP XML subtitles (Netflix / DASH) respecting ttp:tickRate."""
    if not content:
        return []
    root = ET.fromstring(content.lstrip("\ufeff"))
    tick_rate = 10_000_000.0
    for k, v in root.attrib.items():
        if k.endswith("tickRate"):
            try:
                tick_rate = float(v)
            except ValueError:
                pass

    cues: list[Cue] = []
    for elem in root.iter():
        if not elem.tag.endswith("}p") and elem.tag != "p":
            continue
        begin = elem.attrib.get("begin")
        end = elem.attrib.get("end")
        if not begin:
            continue
        start_ms = _parse_ttml_time(begin, tick_rate)
        if end:
            end_ms = _parse_ttml_time(end, tick_rate)
        elif "dur" in elem.attrib:
            end_ms = start_ms + _parse_ttml_time(elem.attrib["dur"], tick_rate)
        else:
            end_ms = start_ms + 2500
        raw_text = " ".join(t.strip() for t in elem.itertext() if t and t.strip())
        cleaned = strip_subtitle_noise(raw_text)
        if cleaned:
            cues.append(Cue(id=len(cues), start_ms=start_ms, end_ms=max(start_ms, end_ms), text=cleaned))
    return cues


def _parse_ass_time(val: str) -> int:
    m = _RE_ASS_TIME.match(val.strip())
    if not m:
        return 0
    h, mn, s, cs = m.groups()
    ms = int(cs) * 10 if len(cs) == 2 else int(cs)
    return (int(h) * 3600 + int(mn) * 60 + int(s)) * 1000 + ms


def parse_ass(content: str) -> list[Cue]:
    """Parse ASS/SSA subtitles (anime/Jellyfin/Bilibili Canvas renderers)."""
    if not content:
        return []
    cues: list[Cue] = []
    text = content.lstrip("\ufeff").replace("\r\n", "\n")
    in_events = False
    field_order: list[str] = []

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            in_events = stripped.lower() == "[events]"
            continue
        if not in_events:
            continue
        if stripped.lower().startswith("format:"):
            field_order = [f.strip().lower() for f in stripped.split(":", 1)[1].split(",")]
            continue
        if stripped.lower().startswith("dialogue:"):
            raw = stripped.split(":", 1)[1].lstrip()
            num_fields = len(field_order) if field_order else 10
            parts = raw.split(",", num_fields - 1)
            if len(parts) < 4:
                continue
            start_idx = field_order.index("start") if "start" in field_order else 1
            end_idx = field_order.index("end") if "end" in field_order else 2
            text_idx = field_order.index("text") if "text" in field_order else len(parts) - 1
            if max(start_idx, end_idx, text_idx) >= len(parts):
                continue
            start_ms = _parse_ass_time(parts[start_idx])
            end_ms = max(start_ms, _parse_ass_time(parts[end_idx]))
            cleaned = strip_subtitle_noise(parts[text_idx])
            if cleaned:
                cues.append(Cue(id=len(cues), start_ms=start_ms, end_ms=end_ms, text=cleaned))
    return cues


def parse_subtitle(content: str, fmt: str = "auto") -> list[Cue]:
    """Auto-detect or parse explicit subtitle format into Canonical Cues."""
    fmt_l = fmt.lower()
    if fmt_l == "auto":
        stripped = content.lstrip("\ufeff \t\r\n")
        if stripped.startswith("{"):
            parsed = json.loads(stripped)
            if "events" in parsed:
                return parse_youtube_json3(parsed)
            if "body" in parsed:
                return parse_bilibili_bcc(parsed)
        if stripped.startswith("<"):
            return parse_ttml(stripped)
        if "[Events]" in content or "[Script Info]" in content:
            return parse_ass(content)
        return parse_vtt(content)

    dispatch = {
        "vtt": parse_vtt,
        "srt": parse_srt,
        "json3": parse_youtube_json3,
        "bcc": parse_bilibili_bcc,
        "ttml": parse_ttml,
        "ass": parse_ass,
    }
    if fmt_l not in dispatch:
        raise ValueError(f"Unsupported subtitle format: {fmt}")
    return dispatch[fmt_l](content)


def serialize_vtt(cues: list[Cue]) -> str:
    """Serialize Canonical Cues back to standard WebVTT (for Blob track / native iOS/PiP)."""
    lines = ["WEBVTT", ""]
    for cue in cues:
        lines.append(f"{_format_vtt_ms(cue.start_ms)} --> {_format_vtt_ms(cue.end_ms)}")
        lines.append(cue.text)
        lines.append("")
    return "\n".join(lines)


def merge_clauses(cues: list[Cue], max_gap_ms: int = 800, max_cues: int = 3, max_chars: int = 180) -> list[MergedClause]:
    """Merge fragmented cues that break mid-sentence so NMT translates complete clauses."""
    if not cues:
        return []
    merged: list[MergedClause] = []
    buf: list[Cue] = []

    def _flush() -> None:
        if not buf:
            return
        # Join without extra spaces for CJK text
        texts = [c.text for c in buf]
        is_cjk = any(0x3040 <= ord(ch) <= 0x9FFF for ch in texts[0])
        sep = "" if is_cjk else " "
        merged.append(
            MergedClause(
                cue_ids=[c.id for c in buf],
                weights=[max(1, len(c.text)) for c in buf],
                text=sep.join(texts),
                speaker=buf[0].speaker,
                start_ms=buf[0].start_ms,
                end_ms=buf[-1].end_ms,
                raw_texts=texts,
            )
        )
        buf.clear()

    for cue in cues:
        if not buf:
            buf.append(cue)
            continue
        prev = buf[-1]
        gap = cue.start_ms - prev.end_ms
        cur_chars = sum(len(c.text) for c in buf) + len(cue.text)
        prev_ended = prev.text.rstrip().endswith(_SENTENCE_END_CHARS)
        speaker_changed = cue.speaker != "N" and cue.speaker != prev.speaker

        if prev_ended or speaker_changed or gap > max_gap_ms or len(buf) >= max_cues or cur_chars > max_chars:
            _flush()
        buf.append(cue)

    _flush()
    return merged


def split_translated_clauses(clause: MergedClause, translated_text: str) -> list[tuple[int, str]]:
    """Split a translated clause back onto original cue IDs proportionally by word boundaries."""
    if len(clause.cue_ids) == 1:
        return [(clause.cue_ids[0], translated_text.strip())]

    words = translated_text.strip().split()
    n = len(clause.cue_ids)
    if len(words) <= n:
        out: list[tuple[int, str]] = []
        for idx, cid in enumerate(clause.cue_ids):
            out.append((cid, words[idx] if idx < len(words) else ""))
        return out

    total_weight = sum(clause.weights) or n
    result: list[tuple[int, str]] = []
    cursor = 0
    for idx, (cid, w) in enumerate(zip(clause.cue_ids, clause.weights)):
        if idx == n - 1:
            chunk = words[cursor:]
        else:
            remaining_cues = n - idx - 1
            target_len = max(1, round((w / total_weight) * len(words)))
            target_len = min(target_len, len(words) - cursor - remaining_cues)
            chunk = words[cursor : cursor + target_len]
            cursor += target_len
        result.append((cid, " ".join(chunk)))
    return result
