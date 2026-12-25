"""Ultra-light WebSocket protocol helpers matching `contracts/protocol.schema.json`.

Binary Audio Frame Layout (6-byte fixed little-endian header):
  [Offset 0: 1B uint8 msg_type]   1=opus_audio, 2=end_of_utterance_flush, 3=pcm16_local_only
  [Offset 1: 1B uint8 lang_flags] 0=auto, 1=en, 2=ja, 3=zh
  [Offset 2..5: 4B uint32_le seq_id]
  [Offset 6..N: payload bytes]

Zero PyTorch/Transformers/FastAPI imports (Hard Invariant #1).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any

from trans2vn.data.pronoun_tagger import DOMAINS, REGISTERS

BINARY_HEADER_STRUCT = struct.Struct("<BBI")
BINARY_HEADER_SIZE = BINARY_HEADER_STRUCT.size  # 6 bytes

BINARY_OPUS_AUDIO = 1
BINARY_EOU_FLUSH = 2
BINARY_PCM16_LOCAL = 3
VALID_BINARY_MSG_TYPES = frozenset((BINARY_OPUS_AUDIO, BINARY_EOU_FLUSH, BINARY_PCM16_LOCAL))
VALID_LANG_FLAGS = frozenset((0, 1, 2, 3))
VALID_RESOLVED_LANG_CODES = frozenset((1, 2, 3))
VALID_SPEAKERS = frozenset(("A", "B", "N"))

ERR_UNAUTHORIZED = "ERR_UNAUTHORIZED"
ERR_BAD_FRAME = "ERR_BAD_FRAME"
ERR_ASR_CAPACITY = "ERR_ASR_CAPACITY"
ERR_DRM_SILENCE = "ERR_DRM_SILENCE"
ERR_RATE_LIMIT = "ERR_RATE_LIMIT"
ERR_INTERNAL = "ERR_INTERNAL"

VALID_ERROR_CODES = frozenset(
    (
        ERR_UNAUTHORIZED,
        ERR_BAD_FRAME,
        ERR_ASR_CAPACITY,
        ERR_DRM_SILENCE,
        ERR_RATE_LIMIT,
        ERR_INTERNAL,
    )
)


class ProtocolError(Exception):
    """Structured protocol violation mapped directly to `ServerError` frames."""

    def __init__(self, code: str, msg: str, q: int | None = None) -> None:
        super().__init__(msg)
        self.code = code if code in VALID_ERROR_CODES else ERR_BAD_FRAME
        self.msg = msg
        self.q = q


@dataclass(slots=True)
class BinaryAudioFrame:
    msg_type: int
    lang_flags: int
    seq_id: int
    payload: bytes


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def pack_binary_frame(msg_type: int, lang_flags: int, seq_id: int, payload: bytes = b"") -> bytes:
    """Pack a 6-byte binary audio header `[1B type][1B lang][4B uint32_le seq_id]` + payload."""
    if msg_type not in VALID_BINARY_MSG_TYPES:
        raise ValueError(f"Invalid binary msg_type: {msg_type}")
    if lang_flags not in VALID_LANG_FLAGS:
        raise ValueError(f"Invalid lang_flags: {lang_flags}")
    if not _is_strict_int(seq_id) or not (0 <= seq_id <= 0xFFFFFFFF):
        raise ValueError(f"Invalid uint32 seq_id: {seq_id}")
    return BINARY_HEADER_STRUCT.pack(msg_type, lang_flags, seq_id) + payload


def unpack_binary_frame(data: bytes | bytearray | memoryview) -> BinaryAudioFrame:
    """Unpack and strictly validate a 6-byte binary audio WebSocket frame."""
    buf = bytes(data)
    if len(buf) < BINARY_HEADER_SIZE:
        raise ProtocolError(ERR_BAD_FRAME, f"Binary frame too short: {len(buf)} < {BINARY_HEADER_SIZE}")
    msg_type, lang_flags, seq_id = BINARY_HEADER_STRUCT.unpack_from(buf, 0)
    if msg_type not in VALID_BINARY_MSG_TYPES:
        raise ProtocolError(ERR_BAD_FRAME, f"Unsupported binary msg_type: {msg_type}", q=seq_id)
    if lang_flags not in VALID_LANG_FLAGS:
        raise ProtocolError(ERR_BAD_FRAME, f"Unsupported binary lang_flags: {lang_flags}", q=seq_id)
    return BinaryAudioFrame(
        msg_type=msg_type,
        lang_flags=lang_flags,
        seq_id=seq_id,
        payload=buf[BINARY_HEADER_SIZE:],
    )


def decode_json_frame(raw: str | bytes) -> dict[str, Any]:
    """Parse a JSON text frame and ensure top-level object with string `t` discriminator."""
    try:
        obj = json.loads(raw)
    except Exception as exc:
        raise ProtocolError(ERR_BAD_FRAME, f"Malformed JSON frame: {exc}") from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("t"), str):
        raise ProtocolError(ERR_BAD_FRAME, "Frame must be a JSON object with string field 't'")
    return obj


def encode_json_frame(frame: dict[str, Any]) -> str:
    """Serialize a protocol frame with minimal wire overhead."""
    return json.dumps(frame, ensure_ascii=False, separators=(",", ":"))


# --- Strict Client Frame Validators (mirroring contracts/protocol.schema.json) ---


def validate_client_auth(frame: dict[str, Any]) -> tuple[str, int]:
    allowed = {"t", "k", "v"}
    if set(frame.keys()) != allowed:
        raise ProtocolError(ERR_BAD_FRAME, "Auth frame must contain exact keys: t, k, v")
    token = frame.get("k")
    version = frame.get("v")
    if not isinstance(token, str) or len(token) < 1:
        raise ProtocolError(ERR_UNAUTHORIZED, "Auth token 'k' must be a non-empty string")
    if not _is_strict_int(version) or version != 1:
        raise ProtocolError(ERR_BAD_FRAME, "Protocol version 'v' must be integer 1")
    return token, version


def validate_ping(frame: dict[str, Any]) -> int:
    if set(frame.keys()) != {"t", "ts"}:
        raise ProtocolError(ERR_BAD_FRAME, "Ping frame must contain exact keys: t, ts")
    ts = frame.get("ts")
    if not _is_strict_int(ts) or ts < 0:
        raise ProtocolError(ERR_BAD_FRAME, "Ping 'ts' must be a non-negative integer")
    return ts


def validate_client_ctx(frame: dict[str, Any]) -> tuple[str, str | None, str | None, list[tuple[str, str]] | None]:
    allowed = {"t", "sid", "dom", "reg", "gl"}
    extra = set(frame.keys()) - allowed
    if extra:
        raise ProtocolError(ERR_BAD_FRAME, f"Unexpected keys in ctx frame: {sorted(extra)}")
    sid = frame.get("sid")
    if not isinstance(sid, str) or not (1 <= len(sid) <= 128):
        raise ProtocolError(ERR_BAD_FRAME, "ctx 'sid' must be a string of length 1..128")

    dom = frame.get("dom")
    if dom is not None and (not isinstance(dom, str) or dom not in DOMAINS):
        raise ProtocolError(ERR_BAD_FRAME, f"Invalid domain 'dom': {dom!r}")

    reg = frame.get("reg")
    if reg is not None and (not isinstance(reg, str) or reg not in REGISTERS):
        raise ProtocolError(ERR_BAD_FRAME, f"Invalid register 'reg': {reg!r}")

    gl_out: list[tuple[str, str]] | None = None
    if "gl" in frame:
        raw_gl = frame["gl"]
        if not isinstance(raw_gl, list) or len(raw_gl) > 200:
            raise ProtocolError(ERR_BAD_FRAME, "ctx 'gl' must be a list of at most 200 [src, tgt] pairs")
        gl_out = []
        for item in raw_gl:
            if (
                not isinstance(item, list)
                or len(item) != 2
                or not isinstance(item[0], str)
                or not isinstance(item[1], str)
                or not item[0]
                or not item[1]
            ):
                raise ProtocolError(ERR_BAD_FRAME, "Each glossary entry must be [non_empty_src, non_empty_tgt]")
            gl_out.append((item[0], item[1]))

    return sid, dom, reg, gl_out


def validate_client_tr(frame: dict[str, Any]) -> tuple[int, int, str, str | None, str]:
    allowed = {"t", "q", "l", "s", "sid", "spk"}
    q_raw = frame.get("q")
    q_err = q_raw if (_is_strict_int(q_raw) and q_raw >= 0) else None
    extra = set(frame.keys()) - allowed
    if extra:
        raise ProtocolError(ERR_BAD_FRAME, f"Unexpected keys in tr frame: {sorted(extra)}", q=q_err)
    if q_err is None:
        raise ProtocolError(ERR_BAD_FRAME, "tr 'q' must be a non-negative integer")
    lang_code = frame.get("l")
    if not _is_strict_int(lang_code) or lang_code not in VALID_LANG_FLAGS:
        raise ProtocolError(ERR_BAD_FRAME, "tr 'l' must be one of 0, 1, 2, 3", q=q_err)
    text = frame.get("s")
    if not isinstance(text, str) or not (1 <= len(text) <= 2000):
        raise ProtocolError(ERR_BAD_FRAME, "tr 's' must be a string of length 1..2000", q=q_err)

    sid = frame.get("sid")
    if sid is not None and (not isinstance(sid, str) or len(sid) > 128):
        raise ProtocolError(ERR_BAD_FRAME, "tr 'sid' must be a string <= 128 chars", q=q_err)

    spk = frame.get("spk", "N")
    if not isinstance(spk, str) or spk not in VALID_SPEAKERS:
        raise ProtocolError(ERR_BAD_FRAME, "tr 'spk' must be 'A', 'B', or 'N'", q=q_err)

    return q_err, lang_code, text, sid, spk


def validate_client_batch(frame: dict[str, Any]) -> tuple[int, int, list[tuple[int, str]], str | None]:
    """Validate batch frame 'b'. Strictly forbids timestamps: cues MUST be `[cueId, text]` only."""
    allowed = {"t", "q", "l", "c", "sid"}
    q_raw = frame.get("q")
    q_err = q_raw if (_is_strict_int(q_raw) and q_raw >= 0) else None
    extra = set(frame.keys()) - allowed
    if extra:
        raise ProtocolError(ERR_BAD_FRAME, f"Unexpected keys in batch frame: {sorted(extra)}", q=q_err)
    if q_err is None:
        raise ProtocolError(ERR_BAD_FRAME, "batch 'q' must be a non-negative integer")
    lang_code = frame.get("l")
    if not _is_strict_int(lang_code) or lang_code not in VALID_LANG_FLAGS:
        raise ProtocolError(ERR_BAD_FRAME, "batch 'l' must be one of 0, 1, 2, 3", q=q_err)
    sid = frame.get("sid")
    if sid is not None and (not isinstance(sid, str) or len(sid) > 128):
        raise ProtocolError(ERR_BAD_FRAME, "batch 'sid' must be a string <= 128 chars", q=q_err)

    raw_cues = frame.get("c")
    if not isinstance(raw_cues, list) or not (1 <= len(raw_cues) <= 128):
        raise ProtocolError(ERR_BAD_FRAME, "batch 'c' must contain 1..128 [cueId, text] pairs", q=q_err)

    cues: list[tuple[int, str]] = []
    for item in raw_cues:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not _is_strict_int(item[0])
            or item[0] < 0
            or not isinstance(item[1], str)
            or len(item[1]) > 2000
        ):
            raise ProtocolError(
                ERR_BAD_FRAME,
                "Each batch cue must strictly be [cueId: int>=0, text: str<=2000] (NO timestamps)",
                q=q_err,
            )
        cues.append((item[0], item[1]))

    return q_err, lang_code, cues, sid


# --- Strict Server Frame Builders (100% compliant with contracts/protocol.schema.json) ---


def build_auth_ok(lanes: list[str], max_asr: int) -> dict[str, Any]:
    return {"t": "ok", "lanes": list(lanes), "max_asr": max(0, int(max_asr))}


def build_pong(ts: int) -> dict[str, Any]:
    return {"t": "q", "ts": max(0, int(ts))}


def build_ctx_ack(sid: str, ok: int = 1) -> dict[str, Any]:
    return {"t": "ctx", "sid": sid, "ok": 1 if ok else 0}


def build_translate_single_resp(
    q: int,
    lang_code: int,
    output: str,
    ms: float,
    cache_hit: bool,
) -> dict[str, Any]:
    resolved_l = lang_code if lang_code in VALID_RESOLVED_LANG_CODES else 1
    return {
        "t": "tr",
        "q": int(q),
        "l": resolved_l,
        "o": output,
        "ms": round(max(0.0, float(ms)), 3),
        "c": 1 if cache_hit else 0,
    }


def build_translate_batch_resp(
    q: int,
    lang_code: int,
    cues: list[tuple[int, str]],
    ms: float,
) -> dict[str, Any]:
    resolved_l = lang_code if lang_code in VALID_RESOLVED_LANG_CODES else 1
    return {
        "t": "b",
        "q": int(q),
        "l": resolved_l,
        "c": [[int(cid), txt] for cid, txt in cues],
        "ms": round(max(0.0, float(ms)), 3),
    }


def build_audio_caption(
    q: int,
    is_final: bool,
    lang_code: int,
    src_text: str,
    vi_text: str,
    asr_ms: float,
    nmt_ms: float,
) -> dict[str, Any]:
    resolved_l = lang_code if lang_code in VALID_RESOLVED_LANG_CODES else 1
    return {
        "t": "cap",
        "q": int(q),
        "f": 1 if is_final else 0,
        "l": resolved_l,
        "s": src_text,
        "o": vi_text,
        "ams": round(max(0.0, float(asr_ms)), 3),
        "nms": round(max(0.0, float(nmt_ms)), 3),
    }


def build_error(code: str, msg: str, q: int | None = None) -> dict[str, Any]:
    safe_code = code if code in VALID_ERROR_CODES else ERR_INTERNAL
    frame: dict[str, Any] = {"t": "err", "code": safe_code, "msg": str(msg)}
    if q is not None and _is_strict_int(q) and q >= 0:
        frame["q"] = q
    return frame
