"""Zero-PyTorch NMT inference engine with bounded LRU cache and length bucketing.

Hard Invariants (AGENTS.md #1, #3):
- NEVER imports `torch`, `transformers`, or `fastapi`.
- Always normalizes source/target via `trans2vn.data` (OpenCC for ZH, NFC for VI).
- Context-aware translation using `pack_context_window` + Session Memory + glossary consistency.
- Bounded LRU Cache (50,000 entries default) keyed by `(src_lang, dom, reg, blake2b_64(norm_text))`.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trans2vn.data.dataset import load_pairs
from trans2vn.data.lang_detect import CODE_TO_LANG, LANG_TO_CODE, detect_lang
from trans2vn.data.normalize import normalize_source, normalize_target
from trans2vn.data.pronoun_tagger import DOMAINS, REGISTERS, pack_context_window
from trans2vn.inference.session_memory import SessionMemoryStore

CacheKey = tuple[str, str, str, bytes]

_DEFAULT_SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample"


def make_cache_key(src_lang: str, dom: str, reg: str, norm_text: str) -> CacheKey:
    """Compute canonical LRU cache key: (src_lang, dom, reg, blake2b_64(norm_text))."""
    digest = hashlib.blake2b(norm_text.encode("utf-8"), digest_size=8).digest()
    return (src_lang, dom, reg, digest)


class BoundedLRUCache:
    """Thread-safe bounded LRU cache (default 50,000 entries, ~15 MB RAM)."""

    def __init__(self, maxsize: int = 50_000) -> None:
        if maxsize < 0:
            raise ValueError("maxsize must be >= 0")
        self.maxsize = maxsize
        self._lock = threading.Lock()
        self._store: OrderedDict[CacheKey, str] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: CacheKey) -> str | None:
        if self.maxsize == 0:
            self.misses += 1
            return None
        with self._lock:
            val = self._store.get(key)
            if val is None:
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return val

    def put(self, key: CacheKey, value: str) -> None:
        if self.maxsize == 0:
            return
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = value
            else:
                self._store[key] = value
                if len(self._store) > self.maxsize:
                    self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self.hits = 0
            self.misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


@dataclass(slots=True)
class TranslationResult:
    text: str
    src_lang: str
    lang_code: int
    latency_ms: float
    cache_hit: bool


@dataclass(slots=True)
class BatchTranslationResult:
    cues: list[tuple[int, str]]
    src_lang: str
    lang_code: int
    latency_ms: float
    cache_hits: int


class TranslationBackend(ABC):
    """Abstract Zero-PyTorch translation backend."""

    @abstractmethod
    def translate_packed(
        self,
        src_lang: str,
        packed_inputs: list[str],
        raw_sources: list[str],
        dom: str = "general",
        reg: str = "auto",
    ) -> list[str]:
        """Translate a batch of packed context strings into Vietnamese."""


class SampleDictionaryBackend(TranslationBackend):
    """Deterministic offline backend loading `data/sample/*.jsonl` for instant CI & smoke tests."""

    _FALLBACK_GLOSSES: dict[str, dict[str, str]] = {
        "en": {
            "hello": "xin chào",
            "welcome": "chào mừng",
            "thank you": "cảm ơn",
            "thanks": "cảm ơn",
            "goodbye": "tạm biệt",
            "yes": "vâng",
            "no": "không",
            "please": "vui lòng",
            "subscribe": "đăng ký kênh",
        },
        "ja": {
            "こんにちは": "xin chào",
            "ありがとう": "cảm ơn",
            "始めましょう": "bắt đầu thôi",
            "お願いします": "nhờ bạn nhé",
            "おはよう": "chào buổi sáng",
        },
        "zh": {
            "大家好": "chào mọi người",
            "你好": "xin chào",
            "谢谢": "cảm ơn",
            "欢迎": "chào mừng",
            "开始吧": "bắt đầu thôi",
        },
    }

    def __init__(self, sample_dir: str | Path | None = None) -> None:
        self.sample_dir = Path(sample_dir) if sample_dir is not None else _DEFAULT_SAMPLE_DIR
        self._exact_ctx: dict[tuple[str, str, str, str], str] = {}
        self._exact: dict[tuple[str, str], str] = {}
        self._lower_en: dict[str, str] = {}
        self._load_samples()

    def _load_samples(self) -> None:
        if not self.sample_dir.exists():
            return
        for fname in ("train.jsonl", "valid.jsonl", "test.jsonl"):
            path = self.sample_dir / fname
            if not path.exists():
                continue
            for pair in load_pairs(path, auto_tag_register=False):
                self._exact_ctx[(pair.src_lang, pair.domain, pair.register, pair.src)] = pair.tgt
                self._exact.setdefault((pair.src_lang, pair.src), pair.tgt)
                if pair.src_lang == "en":
                    self._lower_en.setdefault(pair.src.lower(), pair.tgt)

    def _fallback_translate(self, src_lang: str, norm_src: str, reg: str) -> str:
        # Check lightweight phrase table first
        table = self._FALLBACK_GLOSSES.get(src_lang, {})
        key = norm_src.lower().strip(" .!?。！？") if src_lang == "en" else norm_src.strip(" .!?。！？")
        if key in table:
            base = table[key]
            base = base[0].upper() + base[1:] if base else base
            if reg == "minh-ban":
                return f"{base} nha"
            if reg == "toi-ban":
                return f"{base} ạ"
            return base
        # Deterministic passthrough fallback keeping source readable in offline/CI mode
        return norm_src

    def translate_packed(
        self,
        src_lang: str,
        packed_inputs: list[str],
        raw_sources: list[str],
        dom: str = "general",
        reg: str = "auto",
    ) -> list[str]:
        outputs: list[str] = []
        for raw_src in raw_sources:
            out = self._exact_ctx.get((src_lang, dom, reg, raw_src))
            if out is None:
                out = self._exact.get((src_lang, raw_src))
            if out is None and src_lang == "en":
                out = self._lower_en.get(raw_src.lower())
            if out is None:
                out = self._fallback_translate(src_lang, raw_src, reg)
            outputs.append(out)
        return outputs


class CTranslate2Backend(TranslationBackend):
    """Lazy-loaded pairwise CTranslate2 INT8 backend (Zero-PyTorch)."""

    def __init__(
        self,
        model_dirs: dict[str, str | Path],
        intra_threads: int = 1,
        inter_threads: int = 1,
        compute_type: str = "int8",
        beam_size: int = 1,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 3,
        max_decoding_length: int = 160,
    ) -> None:
        self.model_dirs = {k: Path(v) for k, v in model_dirs.items()}
        self.intra_threads = intra_threads
        self.inter_threads = inter_threads
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.repetition_penalty = repetition_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.max_decoding_length = max_decoding_length
        self._lock = threading.Lock()
        self._translators: dict[str, Any] = {}
        self._tokenizers: dict[str, tuple[Any, Any]] = {}
        self._model_meta: dict[str, dict[str, Any]] = {}

    @staticmethod
    def is_available() -> bool:
        try:
            import ctranslate2  # noqa: F401
            import sentencepiece  # noqa: F401
            return True
        except ImportError:
            return False

    def has_model(self, src_lang: str) -> bool:
        d = self.model_dirs.get(src_lang)
        return bool(d and (d / "model.bin").exists())

    @staticmethod
    def _load_model_meta(model_dir: Path) -> dict[str, Any]:
        meta_path = model_dir / "trans2vn_meta.json"
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
        # Stock OPUS-MT layout uses separate source.spm + target.spm and expects raw source sentences.
        if not (model_dir / "spm.model").exists() and (model_dir / "source.spm").exists():
            return {"input_format": "raw", "source_prefix": ""}
        return {"input_format": "packed", "source_prefix": ""}

    def _ensure_loaded(self, src_lang: str) -> tuple[Any, Any, Any, dict[str, Any]]:
        with self._lock:
            if src_lang in self._translators:
                src_sp, tgt_sp = self._tokenizers[src_lang]
                return self._translators[src_lang], src_sp, tgt_sp, self._model_meta[src_lang]

            import ctranslate2
            import sentencepiece as spm

            model_dir = self.model_dirs.get(src_lang)
            if model_dir is None or not (model_dir / "model.bin").exists():
                raise FileNotFoundError(f"CTranslate2 model not found for '{src_lang}': {model_dir}")

            translator = ctranslate2.Translator(
                str(model_dir),
                device="cpu",
                compute_type=self.compute_type,
                intra_threads=self.intra_threads,
                inter_threads=self.inter_threads,
            )
            unified_sp = model_dir / "spm.model"
            src_sp_path = unified_sp if unified_sp.exists() else model_dir / "source.spm"
            tgt_sp_path = unified_sp if unified_sp.exists() else model_dir / "target.spm"
            if not tgt_sp_path.exists():
                tgt_sp_path = src_sp_path

            src_sp = spm.SentencePieceProcessor(model_file=str(src_sp_path))
            tgt_sp = src_sp if tgt_sp_path == src_sp_path else spm.SentencePieceProcessor(model_file=str(tgt_sp_path))
            meta = self._load_model_meta(model_dir)

            self._translators[src_lang] = translator
            self._tokenizers[src_lang] = (src_sp, tgt_sp)
            self._model_meta[src_lang] = meta
            return translator, src_sp, tgt_sp, meta

    def translate_packed(
        self,
        src_lang: str,
        packed_inputs: list[str],
        raw_sources: list[str],
        dom: str = "general",
        reg: str = "auto",
    ) -> list[str]:
        translator, src_sp, tgt_sp, meta = self._ensure_loaded(src_lang)
        input_format = str(meta.get("input_format", "packed")).lower()
        source_prefix = str(meta.get("source_prefix", "") or "")
        texts = raw_sources if input_format == "raw" else packed_inputs
        if source_prefix:
            texts = [f"{source_prefix}{t}" for t in texts]

        tokenized = [src_sp.encode(text, out_type=str) for text in texts]
        results = translator.translate_batch(
            tokenized,
            beam_size=self.beam_size,
            repetition_penalty=self.repetition_penalty,
            no_repeat_ngram_size=self.no_repeat_ngram_size,
            max_decoding_length=self.max_decoding_length,
            batch_type="tokens",
        )
        outputs: list[str] = []
        for res in results:
            tokens = res.hypotheses[0] if res.hypotheses else []
            outputs.append(tgt_sp.decode(tokens))
        return outputs


class OnnxInt8Backend(TranslationBackend):
    """Lazy-loaded ONNX Runtime INT8 encoder-decoder backend (Zero-PyTorch)."""

    def __init__(
        self,
        model_dirs: dict[str, str | Path],
        intra_threads: int = 1,
        inter_threads: int = 1,
        max_decoding_length: int = 160,
    ) -> None:
        self.model_dirs = {k: Path(v) for k, v in model_dirs.items()}
        self.intra_threads = intra_threads
        self.inter_threads = inter_threads
        self.max_decoding_length = max_decoding_length
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[Any, Any, Any]] = {}

    @staticmethod
    def is_available() -> bool:
        try:
            import onnxruntime  # noqa: F401
            import sentencepiece  # noqa: F401
            return True
        except ImportError:
            return False

    def has_model(self, src_lang: str) -> bool:
        d = self.model_dirs.get(src_lang)
        return bool(d and (d / "encoder_int8.onnx").exists() and (d / "decoder_int8.onnx").exists())

    def _ensure_loaded(self, src_lang: str) -> tuple[Any, Any, Any]:
        with self._lock:
            if src_lang in self._sessions:
                return self._sessions[src_lang]

            import onnxruntime as ort
            import sentencepiece as spm

            model_dir = self.model_dirs.get(src_lang)
            if model_dir is None or not self.has_model(src_lang):
                raise FileNotFoundError(f"ONNX INT8 model not found for '{src_lang}': {model_dir}")

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_threads
            opts.inter_op_num_threads = self.inter_threads
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            enc = ort.InferenceSession(str(model_dir / "encoder_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
            dec = ort.InferenceSession(str(model_dir / "decoder_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
            sp = spm.SentencePieceProcessor(model_file=str(model_dir / "spm.model"))
            self._sessions[src_lang] = (enc, dec, sp)
            return enc, dec, sp

    def translate_packed(
        self,
        src_lang: str,
        packed_inputs: list[str],
        raw_sources: list[str],
        dom: str = "general",
        reg: str = "auto",
    ) -> list[str]:
        enc, dec, sp = self._ensure_loaded(src_lang)
        outputs: list[str] = []
        eos_id = sp.eos_id()
        bos_id = sp.bos_id() if sp.bos_id() >= 0 else eos_id
        for text in packed_inputs:
            src_ids = [sp.encode(text, out_type=int) + [eos_id]]
            enc_out = enc.run(None, {"input_ids": src_ids})[0]
            dec_ids = [bos_id]
            for _ in range(self.max_decoding_length):
                logits = dec.run(None, {"decoder_input_ids": [dec_ids], "encoder_hidden_states": enc_out})[0]
                last_step = logits[0][-1]
                next_id = int(max(range(len(last_step)), key=last_step.__getitem__))
                if next_id == eos_id:
                    break
                dec_ids.append(next_id)
            outputs.append(sp.decode(dec_ids[1:]))
        return outputs


def apply_glossary_consistency(
    translated_vi: str,
    norm_src: str,
    glossary: list[tuple[str, str]] | None,
) -> str:
    """Enforce session glossary terminology consistently on Vietnamese output."""
    if not translated_vi or not glossary:
        return translated_vi
    out = translated_vi
    for src_term, tgt_term in glossary:
        if not src_term or not tgt_term:
            continue
        if src_term in norm_src and src_term in out and tgt_term not in out:
            if src_term.isascii():
                out = re.sub(rf"\b{re.escape(src_term)}\b", tgt_term, out, flags=re.IGNORECASE)
            else:
                out = out.replace(src_term, tgt_term)
    return normalize_target(out)


class TranslatorEngine:
    """High-throughput Zero-PyTorch NMT engine with LRU Cache, Session Memory, and Length Bucketing."""

    def __init__(
        self,
        backend: TranslationBackend | None = None,
        model_dirs: dict[str, str | Path] | None = None,
        session_memory: SessionMemoryStore | None = None,
        lru_cache_size: int = 50_000,
        intra_threads: int = 1,
        inter_threads: int = 1,
        max_prev_context: int = 3,
        max_bucket_size: int = 16,
        sample_dir: str | Path | None = None,
    ) -> None:
        self.session_memory = session_memory if session_memory is not None else SessionMemoryStore()
        self.cache = BoundedLRUCache(maxsize=lru_cache_size)
        self.max_prev_context = max_prev_context
        self.max_bucket_size = max(1, max_bucket_size)

        self._fallback_backend = SampleDictionaryBackend(sample_dir=sample_dir)
        self._ct2_backend: CTranslate2Backend | None = None
        self._onnx_backend: OnnxInt8Backend | None = None
        self._explicit_backend = backend

        if backend is None and model_dirs:
            if CTranslate2Backend.is_available():
                self._ct2_backend = CTranslate2Backend(
                    model_dirs=model_dirs,
                    intra_threads=intra_threads,
                    inter_threads=inter_threads,
                )
            elif OnnxInt8Backend.is_available():
                self._onnx_backend = OnnxInt8Backend(
                    model_dirs=model_dirs,
                    intra_threads=intra_threads,
                    inter_threads=inter_threads,
                )

    def _select_backend(self, src_lang: str) -> TranslationBackend:
        if self._explicit_backend is not None:
            return self._explicit_backend
        if self._ct2_backend is not None and self._ct2_backend.has_model(src_lang):
            return self._ct2_backend
        if self._onnx_backend is not None and self._onnx_backend.has_model(src_lang):
            return self._onnx_backend
        return self._fallback_backend

    @staticmethod
    def resolve_lang(src_lang: str | int, sample_text: str) -> tuple[str, int]:
        """Resolve explicit or auto language code into canonical ('en'|'ja'|'zh', 1|2|3)."""
        if isinstance(src_lang, int):
            lang_str = CODE_TO_LANG.get(src_lang, "auto")
        else:
            lang_str = (src_lang or "auto").strip().lower()
            if lang_str.startswith("zh"):
                lang_str = "zh"

        if lang_str not in ("en", "ja", "zh"):
            lang_str = detect_lang(sample_text, default="en")
        return lang_str, LANG_TO_CODE[lang_str]

    def _resolve_context(
        self,
        sid: str | None,
        dom: str | None,
        reg: str | None,
        glossary: list[tuple[str, str]] | None,
    ) -> tuple[str, str, list[tuple[str, str]], list[str]]:
        if sid:
            s_dom, s_reg, s_gl, s_prev = self.session_memory.snapshot(sid)
        else:
            s_dom, s_reg, s_gl, s_prev = "general", "auto", [], []

        eff_dom = dom if (dom and dom in DOMAINS) else s_dom
        eff_reg = reg if (reg and reg in REGISTERS) else s_reg
        eff_gl = glossary if glossary is not None else s_gl
        return eff_dom, eff_reg, eff_gl, s_prev

    def translate_single(
        self,
        text: str,
        src_lang: str | int = "auto",
        sid: str | None = None,
        speaker: str = "N",
        dom: str | None = None,
        reg: str | None = None,
        glossary: list[tuple[str, str]] | None = None,
    ) -> TranslationResult:
        """Translate a single live subtitle utterance with LRU cache + Session Memory."""
        t0 = time.perf_counter()
        lang_str, lang_code = self.resolve_lang(src_lang, text)
        norm_src = normalize_source(text, lang=lang_str)
        if not norm_src:
            return TranslationResult(
                text="",
                src_lang=lang_str,
                lang_code=lang_code,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                cache_hit=True,
            )

        eff_dom, eff_reg, eff_gl, prev_texts = self._resolve_context(sid, dom, reg, glossary)
        cache_key = make_cache_key(lang_str, eff_dom, eff_reg, norm_src)
        cached = self.cache.get(cache_key)
        if cached is not None:
            final_vi = apply_glossary_consistency(cached, norm_src, eff_gl)
            if sid:
                self.session_memory.record_turn(sid, norm_src, final_vi, speaker=speaker)
            return TranslationResult(
                text=final_vi,
                src_lang=lang_str,
                lang_code=lang_code,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                cache_hit=True,
            )

        packed = pack_context_window(
            cur_text=norm_src,
            prev_texts=prev_texts,
            domain=eff_dom,
            register=eff_reg,
            speaker=speaker,
            glossary=eff_gl,
            max_prev=self.max_prev_context,
        )
        backend = self._select_backend(lang_str)
        raw_out = backend.translate_packed(lang_str, [packed], [norm_src], dom=eff_dom, reg=eff_reg)[0]
        norm_vi = normalize_target(raw_out)
        self.cache.put(cache_key, norm_vi)

        final_vi = apply_glossary_consistency(norm_vi, norm_src, eff_gl)
        if sid:
            self.session_memory.record_turn(sid, norm_src, final_vi, speaker=speaker)

        return TranslationResult(
            text=final_vi,
            src_lang=lang_str,
            lang_code=lang_code,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            cache_hit=False,
        )

    def translate_batch(
        self,
        cues: list[tuple[int, str]],
        src_lang: str | int = "auto",
        sid: str | None = None,
        dom: str | None = None,
        reg: str | None = None,
        glossary: list[tuple[str, str]] | None = None,
    ) -> BatchTranslationResult:
        """Translate a batch of `[cueId, text]` pairs using sliding-window context & length bucketing."""
        t0 = time.perf_counter()
        if not cues:
            lang_str, lang_code = self.resolve_lang(src_lang, "")
            return BatchTranslationResult(cues=[], src_lang=lang_str, lang_code=lang_code, latency_ms=0.0, cache_hits=0)

        joined_probe = " ".join(txt for _, txt in cues[:5] if txt)
        lang_str, lang_code = self.resolve_lang(src_lang, joined_probe)
        eff_dom, eff_reg, eff_gl, session_prev = self._resolve_context(sid, dom, reg, glossary)

        norm_sources = [normalize_source(txt, lang=lang_str) for _, txt in cues]
        outputs: list[str] = [""] * len(cues)
        cache_hits = 0

        # Track cache misses with their original index, packed context, norm source, and cache key
        misses: list[tuple[int, str, str, CacheKey]] = []

        for idx, norm_src in enumerate(norm_sources):
            if not norm_src:
                outputs[idx] = ""
                cache_hits += 1
                continue
            ckey = make_cache_key(lang_str, eff_dom, eff_reg, norm_src)
            cached = self.cache.get(ckey)
            if cached is not None:
                outputs[idx] = apply_glossary_consistency(cached, norm_src, eff_gl)
                cache_hits += 1
                continue

            # Sliding-window context: combine session memory + preceding cues in this batch + next cue
            rolling_prev = (session_prev + [s for s in norm_sources[:idx] if s])[-self.max_prev_context :]
            next_text = norm_sources[idx + 1] if idx + 1 < len(norm_sources) and norm_sources[idx + 1] else None
            packed = pack_context_window(
                cur_text=norm_src,
                prev_texts=rolling_prev,
                next_text=next_text,
                domain=eff_dom,
                register=eff_reg,
                glossary=eff_gl,
                max_prev=self.max_prev_context,
            )
            misses.append((idx, packed, norm_src, ckey))

        if misses:
            # Length bucketing: sort by packed input length to minimize padding waste in CT2/ONNX
            misses.sort(key=lambda item: len(item[1]))
            backend = self._select_backend(lang_str)
            for start in range(0, len(misses), self.max_bucket_size):
                bucket = misses[start : start + self.max_bucket_size]
                packed_batch = [item[1] for item in bucket]
                raw_batch = [item[2] for item in bucket]
                translated_batch = backend.translate_packed(
                    lang_str,
                    packed_batch,
                    raw_batch,
                    dom=eff_dom,
                    reg=eff_reg,
                )
                for (orig_idx, _packed, norm_src, ckey), raw_vi in zip(bucket, translated_batch):
                    norm_vi = normalize_target(raw_vi)
                    self.cache.put(ckey, norm_vi)
                    outputs[orig_idx] = apply_glossary_consistency(norm_vi, norm_src, eff_gl)

        # Persist trailing turns into Session Memory for continuity across subsequent batches
        if sid:
            tail_start = max(0, len(cues) - self.max_prev_context)
            for i in range(tail_start, len(cues)):
                if norm_sources[i]:
                    self.session_memory.record_turn(sid, norm_sources[i], outputs[i])

        out_cues = [(cue_id, outputs[i]) for i, (cue_id, _) in enumerate(cues)]
        return BatchTranslationResult(
            cues=out_cues,
            src_lang=lang_str,
            lang_code=lang_code,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            cache_hits=cache_hits,
        )
