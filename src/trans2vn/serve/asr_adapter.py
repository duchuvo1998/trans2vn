"""Pluggable Zero-PyTorch Streaming ASR adapter with Energy VAD, Opus/PCM16 decode, and DRM Silence detection.

Hard Invariants (AGENTS.md #1, #4):
- NEVER imports `torch`, `transformers`, or `fastapi`.
- Detects FairPlay/CORS sustained digital silence (> 3.0s) and flags `ERR_DRM_SILENCE`.
- Supports `sherpa-onnx` streaming INT8 recognizers when installed + deterministic `StubStreamingASR` for offline CI/tests.
"""

from __future__ import annotations

import array
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

from trans2vn.data.lang_detect import CODE_TO_LANG, detect_lang
from trans2vn.serve.protocol import BINARY_EOU_FLUSH, BINARY_OPUS_AUDIO, BINARY_PCM16_LOCAL

SAMPLE_RATE_HZ = 16_000
BYTES_PER_SAMPLE = 2  # 16-bit signed LE PCM
DEFAULT_OPUS_FRAME_MS = 20.0


@dataclass(slots=True)
class ASRChunkResult:
    text: str
    is_final: bool
    lang: str
    asr_ms: float
    drm_silence: bool = False


class EnergyVAD:
    """Zero-dependency RMS energy voice activity detector on 16kHz PCM16 LE mono frames."""

    def __init__(self, rms_threshold: float = 250.0) -> None:
        self.rms_threshold = rms_threshold

    @staticmethod
    def compute_rms(pcm16: bytes) -> float:
        n_samples = len(pcm16) // BYTES_PER_SAMPLE
        if n_samples == 0:
            return 0.0
        samples = array.array("h")
        samples.frombytes(pcm16[: n_samples * BYTES_PER_SAMPLE])
        sum_sq = sum(s * s for s in samples)
        return math.sqrt(sum_sq / n_samples)

    def is_speech(self, pcm16: bytes) -> bool:
        return self.compute_rms(pcm16) >= self.rms_threshold


class SilenceDetector:
    """Detects sustained digital silence (> threshold_sec) typical of FairPlay DRM / CORS muted capture."""

    def __init__(
        self,
        threshold_sec: float = 3.0,
        silence_rms_ceiling: float = 15.0,
        sample_rate: int = SAMPLE_RATE_HZ,
    ) -> None:
        self.threshold_sec = threshold_sec
        self.silence_rms_ceiling = silence_rms_ceiling
        self.sample_rate = sample_rate
        self.consecutive_silence_sec = 0.0
        self._alerted_in_current_streak = False

    def reset(self) -> None:
        self.consecutive_silence_sec = 0.0
        self._alerted_in_current_streak = False

    def observe(self, pcm16: bytes, duration_sec: float | None = None) -> bool:
        """Observe one decoded audio frame; returns True once silence exceeds `threshold_sec`."""
        if duration_sec is None:
            n_samples = len(pcm16) // BYTES_PER_SAMPLE
            duration_sec = n_samples / float(self.sample_rate) if n_samples > 0 else 0.0

        rms = EnergyVAD.compute_rms(pcm16) if pcm16 else 0.0
        if rms <= self.silence_rms_ceiling:
            self.consecutive_silence_sec += duration_sec
            if self.consecutive_silence_sec > self.threshold_sec and not self._alerted_in_current_streak:
                self._alerted_in_current_streak = True
                return True
            return False

        self.consecutive_silence_sec = 0.0
        self._alerted_in_current_streak = False
        return False


class AudioFrameDecoder:
    """Decodes PCM16 local frames or Opus Internet frames into 16kHz mono PCM16 bytes."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE_HZ,
        opus_decode_fn: Callable[[bytes], bytes] | None = None,
        opus_frame_samples: int = 320,  # 20ms @ 16kHz
    ) -> None:
        self.sample_rate = sample_rate
        self.opus_frame_samples = opus_frame_samples
        self._custom_opus_decode = opus_decode_fn
        self._opuslib_decoder: Any = None
        if opus_decode_fn is None:
            try:
                import opuslib  # type: ignore[import-not-found]

                self._opuslib_decoder = opuslib.Decoder(sample_rate, 1)
            except Exception:
                self._opuslib_decoder = None

    def decode(self, msg_type: int, payload: bytes) -> tuple[bytes, float]:
        """Return `(pcm16_bytes, duration_sec)` for a binary audio frame."""
        if msg_type == BINARY_EOU_FLUSH or not payload:
            return b"", 0.0
        if msg_type == BINARY_PCM16_LOCAL:
            dur = (len(payload) // BYTES_PER_SAMPLE) / float(self.sample_rate)
            return payload, dur
        if msg_type == BINARY_OPUS_AUDIO:
            if self._custom_opus_decode is not None:
                pcm = self._custom_opus_decode(payload)
                dur = (len(pcm) // BYTES_PER_SAMPLE) / float(self.sample_rate)
                return pcm, dur
            if self._opuslib_decoder is not None:
                pcm = self._opuslib_decoder.decode(payload, self.opus_frame_samples)
                dur = (len(pcm) // BYTES_PER_SAMPLE) / float(self.sample_rate)
                return pcm, dur
            # Offline/no-opuslib fallback: treat all-zero payload as silent PCM16 of matching length
            # (or default 20ms silence if tiny Opus packet), and non-zero raw payload as pass-through.
            if all(b == 0 for b in payload):
                pcm_len = max(len(payload), self.opus_frame_samples * BYTES_PER_SAMPLE)
                dur = (pcm_len // BYTES_PER_SAMPLE) / float(self.sample_rate)
                return b"\x00" * pcm_len, dur
            dur = max(
                DEFAULT_OPUS_FRAME_MS / 1000.0,
                (len(payload) // BYTES_PER_SAMPLE) / float(self.sample_rate),
            )
            return payload, dur
        raise ValueError(f"Unsupported binary audio msg_type: {msg_type}")


class StreamingASRSession(ABC):
    """Per-connection stateful streaming ASR session."""

    @abstractmethod
    def process_frame(self, msg_type: int, lang_flags: int, seq_id: int, payload: bytes) -> ASRChunkResult:
        """Process one binary audio frame (Opus, PCM16, or End-of-Utterance flush)."""

    def close(self) -> None:
        """Release any native stream resources."""


class StreamingASRBackend(ABC):
    """Factory creating isolated per-connection streaming ASR sessions."""

    @abstractmethod
    def create_session(self, drm_silence_sec: float = 3.0) -> StreamingASRSession:
        """Create a new streaming ASR session."""


class _StubASRSession(StreamingASRSession):
    """Deterministic offline ASR session supporting Energy VAD, DRM silence (>3s), and text markers."""

    def __init__(
        self,
        drm_silence_sec: float = 3.0,
        opus_decode_fn: Callable[[bytes], bytes] | None = None,
        canned_transcripts: dict[str, str] | None = None,
    ) -> None:
        self.vad = EnergyVAD()
        self.silence = SilenceDetector(threshold_sec=drm_silence_sec)
        self.decoder = AudioFrameDecoder(opus_decode_fn=opus_decode_fn)
        self.canned_transcripts = canned_transcripts or {
            "en": "Welcome back to the channel everyone!",
            "ja": "皆さんこんにちは、今日の動画へようこそ！",
            "zh": "大家好，欢迎回到今天的直播间！",
        }
        self._buffer_parts: list[str] = []
        self._last_lang: str = "en"

    def process_frame(self, msg_type: int, lang_flags: int, seq_id: int, payload: bytes) -> ASRChunkResult:
        t0 = time.perf_counter()
        explicit_lang = CODE_TO_LANG.get(lang_flags, "auto")

        if msg_type == BINARY_EOU_FLUSH:
            final_text = " ".join(self._buffer_parts).strip()
            self._buffer_parts.clear()
            resolved_lang = explicit_lang if explicit_lang != "auto" else (
                detect_lang(final_text, default=self._last_lang) if final_text else self._last_lang
            )
            return ASRChunkResult(
                text=final_text,
                is_final=True,
                lang=resolved_lang,
                asr_ms=(time.perf_counter() - t0) * 1000.0,
                drm_silence=False,
            )

        # Support test-friendly UTF-8 tagged frames: b"TEXT:<utterance>"
        if payload.startswith(b"TEXT:"):
            utterance = payload[5:].decode("utf-8", errors="ignore").strip()
            self.silence.reset()
            if utterance:
                self._buffer_parts.append(utterance)
                resolved_lang = explicit_lang if explicit_lang != "auto" else detect_lang(utterance, default="en")
                self._last_lang = resolved_lang
                return ASRChunkResult(
                    text=" ".join(self._buffer_parts),
                    is_final=False,
                    lang=resolved_lang,
                    asr_ms=(time.perf_counter() - t0) * 1000.0,
                    drm_silence=False,
                )

        pcm16, dur_sec = self.decoder.decode(msg_type, payload)
        if self.silence.observe(pcm16, duration_sec=dur_sec):
            return ASRChunkResult(
                text="",
                is_final=False,
                lang=explicit_lang if explicit_lang != "auto" else self._last_lang,
                asr_ms=(time.perf_counter() - t0) * 1000.0,
                drm_silence=True,
            )

        if not self.vad.is_speech(pcm16):
            return ASRChunkResult(
                text="",
                is_final=False,
                lang=explicit_lang if explicit_lang != "auto" else self._last_lang,
                asr_ms=(time.perf_counter() - t0) * 1000.0,
                drm_silence=False,
            )

        resolved_lang = explicit_lang if explicit_lang != "auto" else "en"
        self._last_lang = resolved_lang
        transcript = self.canned_transcripts.get(resolved_lang, self.canned_transcripts["en"])
        if not self._buffer_parts or self._buffer_parts[-1] != transcript:
            self._buffer_parts.append(transcript)
        return ASRChunkResult(
            text=" ".join(self._buffer_parts),
            is_final=False,
            lang=resolved_lang,
            asr_ms=(time.perf_counter() - t0) * 1000.0,
            drm_silence=False,
        )


class StubStreamingASR(StreamingASRBackend):
    """Offline deterministic Streaming ASR backend for CI, local dev, and tests."""

    def __init__(
        self,
        opus_decode_fn: Callable[[bytes], bytes] | None = None,
        canned_transcripts: dict[str, str] | None = None,
    ) -> None:
        self.opus_decode_fn = opus_decode_fn
        self.canned_transcripts = canned_transcripts

    def create_session(self, drm_silence_sec: float = 3.0) -> StreamingASRSession:
        return _StubASRSession(
            drm_silence_sec=drm_silence_sec,
            opus_decode_fn=self.opus_decode_fn,
            canned_transcripts=self.canned_transcripts,
        )


class _SherpaOnnxSession(StreamingASRSession):
    """Per-connection streaming sherpa-onnx OnlineRecognizer wrapper."""

    def __init__(
        self,
        recognizer: Any,
        drm_silence_sec: float = 3.0,
        opus_decode_fn: Callable[[bytes], bytes] | None = None,
        default_lang: str = "en",
    ) -> None:
        self.recognizer = recognizer
        self.stream = recognizer.create_stream()
        self.silence = SilenceDetector(threshold_sec=drm_silence_sec)
        self.decoder = AudioFrameDecoder(opus_decode_fn=opus_decode_fn)
        self.default_lang = default_lang
        self._last_text = ""

    def process_frame(self, msg_type: int, lang_flags: int, seq_id: int, payload: bytes) -> ASRChunkResult:
        t0 = time.perf_counter()
        explicit_lang = CODE_TO_LANG.get(lang_flags, "auto")

        if msg_type == BINARY_EOU_FLUSH:
            tail = [0.0] * int(SAMPLE_RATE_HZ * 0.3)
            self.stream.accept_waveform(SAMPLE_RATE_HZ, tail)
            while self.recognizer.is_ready(self.stream):
                self.recognizer.decode_stream(self.stream)
            text = self.recognizer.get_result(self.stream).strip()
            self.recognizer.reset(self.stream)
            self._last_text = ""
            lang = explicit_lang if explicit_lang != "auto" else detect_lang(text, default=self.default_lang)
            return ASRChunkResult(
                text=text,
                is_final=True,
                lang=lang,
                asr_ms=(time.perf_counter() - t0) * 1000.0,
                drm_silence=False,
            )

        pcm16, dur_sec = self.decoder.decode(msg_type, payload)
        if self.silence.observe(pcm16, duration_sec=dur_sec):
            return ASRChunkResult(
                text="",
                is_final=False,
                lang=explicit_lang if explicit_lang != "auto" else self.default_lang,
                asr_ms=(time.perf_counter() - t0) * 1000.0,
                drm_silence=True,
            )

        n_samples = len(pcm16) // BYTES_PER_SAMPLE
        if n_samples > 0:
            samples = array.array("h")
            samples.frombytes(pcm16[: n_samples * BYTES_PER_SAMPLE])
            floats = [s / 32768.0 for s in samples]
            self.stream.accept_waveform(SAMPLE_RATE_HZ, floats)
            while self.recognizer.is_ready(self.stream):
                self.recognizer.decode_stream(self.stream)

        text = self.recognizer.get_result(self.stream).strip()
        is_endpoint = bool(self.recognizer.is_endpoint(self.stream))
        if is_endpoint:
            self.recognizer.reset(self.stream)
            self._last_text = ""
        else:
            if text == self._last_text:
                text = ""
            else:
                self._last_text = text

        lang = explicit_lang if explicit_lang != "auto" else detect_lang(text, default=self.default_lang)
        return ASRChunkResult(
            text=text,
            is_final=is_endpoint,
            lang=lang,
            asr_ms=(time.perf_counter() - t0) * 1000.0,
            drm_silence=False,
        )


class SherpaOnnxASR(StreamingASRBackend):
    """Optional `sherpa-onnx` streaming INT8 ASR wrapper (Zero-PyTorch, ARM64/x86_64 CPU)."""

    def __init__(
        self,
        tokens: str,
        encoder: str,
        decoder: str,
        joiner: str,
        num_threads: int = 1,
        default_lang: str = "en",
        opus_decode_fn: Callable[[bytes], bytes] | None = None,
    ) -> None:
        import sherpa_onnx  # type: ignore[import-not-found]

        self.default_lang = default_lang
        self.opus_decode_fn = opus_decode_fn
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens,
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            num_threads=num_threads,
            sample_rate=SAMPLE_RATE_HZ,
            feature_dim=80,
            enable_endpoint_detection=True,
            decoding_method="greedy_search",
            provider="cpu",
        )

    @staticmethod
    def is_available() -> bool:
        try:
            import sherpa_onnx  # noqa: F401
            return True
        except ImportError:
            return False

    def create_session(self, drm_silence_sec: float = 3.0) -> StreamingASRSession:
        return _SherpaOnnxSession(
            recognizer=self.recognizer,
            drm_silence_sec=drm_silence_sec,
            opus_decode_fn=self.opus_decode_fn,
            default_lang=self.default_lang,
        )
