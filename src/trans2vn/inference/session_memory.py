"""Bounded per-video Session Memory (~10 KB/video) for context-aware live translation.

Stores video-level domain (`dom`), Vietnamese pronoun register (`reg`), glossary (`gl`),
and a rolling window of 3-5 preceding sentences with strict TTL & max-session eviction.
Zero PyTorch/Transformers/FastAPI imports (Hard Invariant #1).
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

from trans2vn.data.pronoun_tagger import DOMAINS, REGISTERS

MAX_GLOSSARY_ITEMS = 200
MAX_SENTENCE_CHARS = 300
MAX_GLOSSARY_TERM_CHARS = 64


@dataclass(slots=True)
class SessionContext:
    """Bounded per-video translation context (~1-10 KB RSS per video)."""

    sid: str
    dom: str = "general"
    reg: str = "auto"
    gl: list[tuple[str, str]] = field(default_factory=list)
    prev_sentences: deque[str] = field(default_factory=lambda: deque(maxlen=5))
    prev_translations: deque[str] = field(default_factory=lambda: deque(maxlen=5))
    last_speaker: str = "N"
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)

    def estimate_bytes(self) -> int:
        """Approximate UTF-8 payload footprint in bytes (target <= 10 KB/video)."""
        total = len(self.sid.encode("utf-8")) + len(self.dom) + len(self.reg) + 64
        for src, tgt in self.gl:
            total += len(src.encode("utf-8")) + len(tgt.encode("utf-8")) + 16
        for sent in self.prev_sentences:
            total += len(sent.encode("utf-8")) + 8
        for trans in self.prev_translations:
            total += len(trans.encode("utf-8")) + 8
        return total


class SessionMemoryStore:
    """Thread-safe bounded LRU + TTL store for active video sessions."""

    def __init__(
        self,
        max_sessions: int = 1024,
        ttl_sec: float = 1800.0,
        max_prev: int = 5,
        max_glossary: int = MAX_GLOSSARY_ITEMS,
        time_fn=time.monotonic,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        if ttl_sec <= 0:
            raise ValueError("ttl_sec must be > 0")
        if not (1 <= max_prev <= 10):
            raise ValueError("max_prev must be between 1 and 10")

        self.max_sessions = max_sessions
        self.ttl_sec = ttl_sec
        self.max_prev = max_prev
        self.max_glossary = min(max_glossary, MAX_GLOSSARY_ITEMS)
        self._time_fn = time_fn
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, SessionContext] = OrderedDict()

    def _sanitize_glossary(self, gl: list[tuple[str, str]] | list[list[str]] | None) -> list[tuple[str, str]]:
        if not gl:
            return []
        cleaned: list[tuple[str, str]] = []
        seen: set[str] = set()
        for pair in gl[: self.max_glossary]:
            if len(pair) != 2:
                continue
            src = str(pair[0]).strip()[:MAX_GLOSSARY_TERM_CHARS]
            tgt = str(pair[1]).strip()[:MAX_GLOSSARY_TERM_CHARS]
            if not src or not tgt or src in seen:
                continue
            seen.add(src)
            cleaned.append((src, tgt))
        return cleaned

    def evict_expired(self, now: float | None = None) -> int:
        """Remove sessions that have exceeded `ttl_sec` since their last access."""
        ts = self._time_fn() if now is None else now
        removed = 0
        with self._lock:
            expired_keys = [
                sid for sid, ctx in self._sessions.items() if (ts - ctx.updated_at) > self.ttl_sec
            ]
            for sid in expired_keys:
                self._sessions.pop(sid, None)
                removed += 1
        return removed

    def upsert(
        self,
        sid: str,
        dom: str | None = None,
        reg: str | None = None,
        gl: list[tuple[str, str]] | list[list[str]] | None = None,
    ) -> SessionContext:
        """Create or update a video session context and refresh its LRU/TTL timestamp."""
        if not sid or len(sid) > 128:
            raise ValueError("sid must be 1..128 characters")

        now = self._time_fn()
        with self._lock:
            self.evict_expired(now)
            ctx = self._sessions.get(sid)
            if ctx is None:
                ctx = SessionContext(
                    sid=sid,
                    prev_sentences=deque(maxlen=self.max_prev),
                    prev_translations=deque(maxlen=self.max_prev),
                    created_at=now,
                    updated_at=now,
                )
                self._sessions[sid] = ctx
            else:
                self._sessions.move_to_end(sid)
                ctx.updated_at = now

            if dom is not None:
                ctx.dom = dom if dom in DOMAINS else "general"
            if reg is not None:
                ctx.reg = reg if reg in REGISTERS else "auto"
            if gl is not None:
                ctx.gl = self._sanitize_glossary(gl)

            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

            return ctx

    def get(self, sid: str) -> SessionContext | None:
        """Retrieve a live session context, returning None if missing or expired."""
        if not sid:
            return None
        now = self._time_fn()
        with self._lock:
            ctx = self._sessions.get(sid)
            if ctx is None:
                return None
            if (now - ctx.updated_at) > self.ttl_sec:
                self._sessions.pop(sid, None)
                return None
            ctx.updated_at = now
            self._sessions.move_to_end(sid)
            return ctx

    def get_or_create(self, sid: str) -> SessionContext:
        """Return existing live session or initialize a default one."""
        ctx = self.get(sid)
        if ctx is not None:
            return ctx
        return self.upsert(sid)

    def record_turn(
        self,
        sid: str,
        src_text: str,
        tgt_text: str | None = None,
        speaker: str = "N",
    ) -> SessionContext:
        """Append a translated turn into the session's bounded rolling window."""
        now = self._time_fn()
        with self._lock:
            ctx = self.get_or_create(sid)
            trimmed_src = src_text.strip()[:MAX_SENTENCE_CHARS]
            if trimmed_src:
                ctx.prev_sentences.append(trimmed_src)
            if tgt_text:
                trimmed_tgt = tgt_text.strip()[:MAX_SENTENCE_CHARS]
                if trimmed_tgt:
                    ctx.prev_translations.append(trimmed_tgt)
            if speaker in ("A", "B", "N"):
                ctx.last_speaker = speaker
            ctx.updated_at = now
            self._sessions.move_to_end(sid)
            return ctx

    def delete(self, sid: str) -> bool:
        """Delete a session explicitly."""
        with self._lock:
            return self._sessions.pop(sid, None) is not None

    def snapshot(self, sid: str) -> tuple[str, str, list[tuple[str, str]], list[str]]:
        """Thread-safe snapshot of (dom, reg, glossary, prev_sentences) for inference."""
        with self._lock:
            ctx = self.get(sid)
            if ctx is None:
                return "general", "auto", [], []
            return ctx.dom, ctx.reg, list(ctx.gl), list(ctx.prev_sentences)

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)
