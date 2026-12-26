"""SentencePiece Unigram tokenizer wrapper with pure-Python fallback & Browser WASM vocab.json export.

Supports:
- Real `sentencepiece` Unigram training/inference when installed:
    vocab_size, character_coverage=0.9995, byte_fallback=True,
    split_digits=True, normalization_rule_name="nmt_nfkc"
- Pure-Python `SimpleSubwordTokenizer` fallback for offline CI/Codespace and shared WASM `vocab.json`
- Control tokens for long-context & Vietnamese register control:
    <pad>, <bos>, <eos>, <unk>, <prev>, <cur>, <next>, <term>,
    <spk:A>, <spk:B>, <dom:...>, <reg:...>
"""

from __future__ import annotations

import json
import math
import re
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from trans2vn.data.pronoun_tagger import DOMAINS, REGISTERS

try:
    import sentencepiece as _spm  # type: ignore[import-not-found]

    SENTENCEPIECE_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _spm = None
    SENTENCEPIECE_AVAILABLE = False

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

CORE_SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)
CONTEXT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<prev>",
    "<cur>",
    "<next>",
    "<term>",
    "<spk:A>",
    "<spk:B>",
)

_SPIECE_UNDERLINE = "\u2581"
_RE_BYTE_TOKEN = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_RE_CJK_OR_KANA = re.compile(
    r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]"
)
_RE_TOKEN_CHUNK = re.compile(
    r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]"
    r"|[0-9]"
    r"|[A-Za-zÀ-ỹ]+(?:'[A-Za-z]+)?"
    r"|\s+"
    r"|[^\s]"
)


def build_user_defined_symbols() -> list[str]:
    """Return ordered list of non-core special control tokens for SentencePiece user_defined_symbols."""
    symbols: list[str] = list(CONTEXT_SPECIAL_TOKENS)
    symbols.extend(f"<dom:{dom}>" for dom in DOMAINS)
    symbols.extend(f"<reg:{reg}>" for reg in REGISTERS)
    # Deduplicate preserving order
    return list(dict.fromkeys(symbols))


def build_special_tokens() -> list[str]:
    """Return complete ordered list of special tokens starting with <pad>, <bos>, <eos>, <unk>."""
    return list(CORE_SPECIAL_TOKENS) + build_user_defined_symbols()


@dataclass
class TokenizerConfig:
    """Configuration matching SentencePiece Unigram spec in plans/02-model-and-training.md."""

    vocab_size: int = 16000
    character_coverage: float = 0.9995
    byte_fallback: bool = True
    split_digits: bool = True
    normalization_rule_name: str = "nmt_nfkc"
    model_type: str = "unigram"
    user_defined_symbols: list[str] = field(default_factory=build_user_defined_symbols)

    def to_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "character_coverage": self.character_coverage,
            "byte_fallback": self.byte_fallback,
            "split_digits": self.split_digits,
            "normalization_rule_name": self.normalization_rule_name,
            "model_type": self.model_type,
            "user_defined_symbols": list(self.user_defined_symbols),
        }

    @classmethod
    def from_dict(cls, data: dict) -> TokenizerConfig:
        return cls(
            vocab_size=int(data.get("vocab_size", 16000)),
            character_coverage=float(data.get("character_coverage", 0.9995)),
            byte_fallback=bool(data.get("byte_fallback", True)),
            split_digits=bool(data.get("split_digits", True)),
            normalization_rule_name=str(data.get("normalization_rule_name", "nmt_nfkc")),
            model_type=str(data.get("model_type", "unigram")),
            user_defined_symbols=list(data.get("user_defined_symbols", build_user_defined_symbols())),
        )


def _normalize_text_for_spm(text: str, rule_name: str) -> str:
    if not text:
        return ""
    if "nfkc" in rule_name.lower():
        return unicodedata.normalize("NFKC", text)
    return unicodedata.normalize("NFC", text)


class SimpleSubwordTokenizer:
    """Lightweight pure-Python Unigram-style subword tokenizer with byte fallback.

    Designed for:
    - Offline CI/Codespace tests when `sentencepiece` C++ wheel is not installed.
    - Exporting a unified `vocab.json` consumable by Browser WASM (ONNX Runtime Web).
    - Exact round-trip on EN, JA, ZH (CJK), Vietnamese NFC diacritics, and control tokens.
    """

    def __init__(
        self,
        pieces: Sequence[str] | None = None,
        scores: Sequence[float] | None = None,
        config: TokenizerConfig | None = None,
    ) -> None:
        self.config = config or TokenizerConfig()
        self.special_tokens: list[str] = list(CORE_SPECIAL_TOKENS) + list(self.config.user_defined_symbols)
        self._special_set: set[str] = set(self.special_tokens)

        if pieces is None:
            init_pieces: list[str] = list(self.special_tokens)
            init_scores: list[float] = [0.0] * len(init_pieces)
            if self.config.byte_fallback:
                for b in range(256):
                    init_pieces.append(f"<0x{b:02X}>")
                    init_scores.append(-20.0)
            self.pieces = init_pieces
            self.scores = init_scores
        else:
            self.pieces = list(pieces)
            if scores is not None and len(scores) == len(self.pieces):
                self.scores = [float(s) for s in scores]
            else:
                self.scores = [0.0] * len(self.pieces)

        self._rebuild_indices()

    def _rebuild_indices(self) -> None:
        self._piece_to_id: dict[str, int] = {p: i for i, p in enumerate(self.pieces)}
        self._byte_to_id: dict[int, int] = {}
        for i, p in enumerate(self.pieces):
            m = _RE_BYTE_TOKEN.match(p)
            if m:
                self._byte_to_id[int(m.group(1), 16)] = i
        self._max_piece_len: int = max(
            (len(p) for p in self.pieces if p not in self._special_set and not _RE_BYTE_TOKEN.match(p)),
            default=1,
        )
        # Longest special tokens first so regex matches unambiguously
        sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
        self._special_regex = re.compile("(" + "|".join(re.escape(tok) for tok in sorted_specials) + ")")

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    @property
    def pad_id(self) -> int:
        return self._piece_to_id.get(PAD_TOKEN, PAD_ID)

    @property
    def bos_id(self) -> int:
        return self._piece_to_id.get(BOS_TOKEN, BOS_ID)

    @property
    def eos_id(self) -> int:
        return self._piece_to_id.get(EOS_TOKEN, EOS_ID)

    @property
    def unk_id(self) -> int:
        return self._piece_to_id.get(UNK_TOKEN, UNK_ID)

    def piece_to_id(self, piece: str) -> int:
        return self._piece_to_id.get(piece, self.unk_id)

    def id_to_piece(self, token_id: int) -> str:
        if 0 <= token_id < len(self.pieces):
            return self.pieces[token_id]
        return UNK_TOKEN

    def train(self, texts: Iterable[str], config: TokenizerConfig | None = None) -> SimpleSubwordTokenizer:
        """Fit subword pieces from corpus texts respecting vocab_size, byte_fallback, split_digits."""
        if config is not None:
            self.config = config
            self.special_tokens = list(CORE_SPECIAL_TOKENS) + list(self.config.user_defined_symbols)
            self._special_set = set(self.special_tokens)

        pieces: list[str] = list(self.special_tokens)
        scores: list[float] = [0.0] * len(pieces)
        used: set[str] = set(pieces)

        if self.config.byte_fallback:
            for b in range(256):
                tok = f"<0x{b:02X}>"
                if tok not in used:
                    pieces.append(tok)
                    scores.append(-20.0)
                    used.add(tok)

        # Reserve guaranteed underline and ASCII digits if split_digits
        guaranteed = [_SPIECE_UNDERLINE]
        if self.config.split_digits:
            guaranteed.extend(str(d) for d in range(10))
        for sym in guaranteed:
            if sym not in used and len(pieces) < self.config.vocab_size:
                pieces.append(sym)
                scores.append(-5.0)
                used.add(sym)

        char_counts: Counter[str] = Counter()
        subword_counts: Counter[str] = Counter()

        special_re = re.compile(
            "|".join(re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True))
        )

        for raw in texts:
            if not raw:
                continue
            # Strip special tokens before counting natural text stats
            cleaned = special_re.sub(" ", raw)
            norm = _normalize_text_for_spm(cleaned, self.config.normalization_rule_name)
            if not norm:
                continue

            sp_str = _SPIECE_UNDERLINE + re.sub(r"[ \t]+", _SPIECE_UNDERLINE, norm.strip())
            for ch in sp_str:
                char_counts[ch] += 1

            # Extract word/CJK units and common character bigrams/subwords
            prev_word_boundary = True
            for match in _RE_TOKEN_CHUNK.finditer(norm):
                chunk = match.group(0)
                if chunk.isspace():
                    prev_word_boundary = True
                    continue
                if self.config.split_digits and chunk.isdigit():
                    prefix = _SPIECE_UNDERLINE if prev_word_boundary else ""
                    if prefix:
                        subword_counts[prefix + chunk] += 1
                    subword_counts[chunk] += 2
                    prev_word_boundary = False
                    continue

                piece = (_SPIECE_UNDERLINE if prev_word_boundary else "") + chunk
                subword_counts[piece] += 3
                if not prev_word_boundary:
                    subword_counts[chunk] += 2
                # Add subword prefixes/suffixes for longer Latin/Vietnamese words
                if len(chunk) >= 4 and not _RE_CJK_OR_KANA.search(chunk):
                    mid = len(chunk) // 2
                    subword_counts[(_SPIECE_UNDERLINE if prev_word_boundary else "") + chunk[:mid]] += 1
                    subword_counts[chunk[mid:]] += 1
                prev_word_boundary = False

            # CJK bigrams help compact JA/ZH segmentation
            cjk_runs = re.findall(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]{2,}", norm)
            for run in cjk_runs:
                for i in range(len(run) - 1):
                    subword_counts[run[i : i + 2]] += 2

        remaining = max(0, self.config.vocab_size - len(pieces))

        # 1. Include characters covering `character_coverage`
        total_chars = sum(char_counts.values())
        if total_chars > 0 and remaining > 0:
            covered = 0
            target_cov = total_chars * self.config.character_coverage
            for ch, cnt in char_counts.most_common():
                if ch not in used and remaining > 0:
                    pieces.append(ch)
                    scores.append(math.log((cnt + 1.0) / (total_chars + 1.0)))
                    used.add(ch)
                    remaining -= 1
                covered += cnt
                if covered >= target_cov:
                    break

        # 2. Fill remaining budget with highest-frequency subwords
        total_sw = sum(subword_counts.values()) or 1
        for sw, cnt in subword_counts.most_common():
            if remaining <= 0:
                break
            if sw in used or not sw:
                continue
            if self.config.split_digits and len(sw) > 1 and any(c.isdigit() for c in sw):
                # Allow single underline + single digit, disallow multi-digit merged tokens
                if not (len(sw) == 2 and sw[0] == _SPIECE_UNDERLINE and sw[1].isdigit()):
                    continue
            pieces.append(sw)
            scores.append(math.log((cnt + 1.0) / (total_sw + 1.0)))
            used.add(sw)
            remaining -= 1

        self.pieces = pieces
        self.scores = scores
        self._rebuild_indices()
        return self

    def _encode_plain_segment(self, text: str, leading_space: bool) -> list[str]:
        norm = _normalize_text_for_spm(text, self.config.normalization_rule_name)
        if not norm:
            return []

        # Convert spaces to SentencePiece underline while preserving leading space intent
        converted = re.sub(r"[ \t\r\n]+", _SPIECE_UNDERLINE, norm)
        if leading_space and not converted.startswith(_SPIECE_UNDERLINE):
            converted = _SPIECE_UNDERLINE + converted
        if not leading_space and converted.startswith(_SPIECE_UNDERLINE) and not text[0].isspace():
            converted = converted[1:]

        out_pieces: list[str] = []
        n = len(converted)
        i = 0
        max_len = self._max_piece_len

        while i < n:
            ch = converted[i]
            if self.config.split_digits and ch.isdigit():
                if ch in self._piece_to_id:
                    out_pieces.append(ch)
                else:
                    out_pieces.extend(self._char_to_fallback_pieces(ch))
                i += 1
                continue

            matched: str | None = None
            end_limit = min(n, i + max_len)
            # Longest-match greedy segmentation (respecting split_digits)
            for j in range(end_limit, i, -1):
                cand = converted[i:j]
                if self.config.split_digits and len(cand) > 1 and any(c.isdigit() for c in cand):
                    if not (len(cand) == 2 and cand[0] == _SPIECE_UNDERLINE and cand[1].isdigit()):
                        continue
                if cand in self._piece_to_id and cand not in self._special_set:
                    matched = cand
                    i = j
                    break

            if matched is not None:
                out_pieces.append(matched)
            else:
                out_pieces.extend(self._char_to_fallback_pieces(ch))
                i += 1

        return out_pieces

    def _char_to_fallback_pieces(self, ch: str) -> list[str]:
        if self.config.byte_fallback and self._byte_to_id:
            return [f"<0x{b:02X}>" for b in ch.encode("utf-8")]
        return [UNK_TOKEN]

    def encode_as_pieces(self, text: str) -> list[str]:
        if not text:
            return []
        pieces: list[str] = []
        segments = self._special_regex.split(text)
        seen_content = False
        for seg in segments:
            if not seg:
                continue
            if seg in self._special_set:
                pieces.append(seg)
                seen_content = True
            else:
                stripped = seg.strip()
                if not stripped:
                    continue
                leading_space = (not seen_content) or seg[0].isspace()
                pieces.extend(self._encode_plain_segment(stripped, leading_space=leading_space))
                seen_content = True
        return pieces

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.piece_to_id(p) for p in self.encode_as_pieces(text)]
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out_parts: list[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for token_id in ids:
            piece = self.id_to_piece(int(token_id))
            if piece in self._special_set:
                if skip_special_tokens:
                    continue
                _flush_bytes()
                if out_parts and not out_parts[-1].endswith((" ", _SPIECE_UNDERLINE)):
                    out_parts.append(" ")
                out_parts.append(piece)
                continue

            m = _RE_BYTE_TOKEN.match(piece)
            if m:
                byte_buf.append(int(m.group(1), 16))
            else:
                _flush_bytes()
                out_parts.append(piece)

        _flush_bytes()
        joined = "".join(out_parts).replace(_SPIECE_UNDERLINE, " ")
        joined = re.sub(r" +", " ", joined).strip()
        return unicodedata.normalize("NFC", joined)

    def to_vocab_dict(self) -> dict:
        """Return Browser-WASM-ready vocabulary dictionary."""
        return {
            "version": 1,
            "backend": "simple_subword",
            "model_type": self.config.model_type,
            "vocab_size": len(self.pieces),
            "pad_id": self.pad_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "unk_id": self.unk_id,
            "byte_fallback": self.config.byte_fallback,
            "split_digits": self.config.split_digits,
            "normalization_rule_name": self.config.normalization_rule_name,
            "special_tokens": list(self.special_tokens),
            "config": self.config.to_dict(),
            "pieces": list(self.pieces),
            "scores": list(self.scores),
        }

    def export_vocab_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_vocab_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    save = export_vocab_json

    @classmethod
    def load(cls, path: str | Path) -> SimpleSubwordTokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = TokenizerConfig.from_dict(data.get("config", data))
        return cls(pieces=data["pieces"], scores=data.get("scores"), config=cfg)


class Trans2VNTokenizer:
    """Unified tokenizer facade wrapping real SentencePiece or SimpleSubwordTokenizer."""

    def __init__(
        self,
        backend: SimpleSubwordTokenizer | object,
        is_sentencepiece: bool = False,
        config: TokenizerConfig | None = None,
        model_path: Path | None = None,
    ) -> None:
        self._backend = backend
        self.is_sentencepiece = is_sentencepiece
        self.config = config or TokenizerConfig()
        self.model_path = model_path
        self._special_set = set(CORE_SPECIAL_TOKENS) | set(self.config.user_defined_symbols)

    @property
    def vocab_size(self) -> int:
        if self.is_sentencepiece:
            return int(self._backend.get_piece_size())  # type: ignore[attr-defined]
        return int(self._backend.vocab_size)  # type: ignore[attr-defined]

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @property
    def unk_id(self) -> int:
        return UNK_ID

    def piece_to_id(self, piece: str) -> int:
        if self.is_sentencepiece:
            return int(self._backend.piece_to_id(piece))  # type: ignore[attr-defined]
        return self._backend.piece_to_id(piece)  # type: ignore[attr-defined]

    def id_to_piece(self, token_id: int) -> str:
        if self.is_sentencepiece:
            return str(self._backend.id_to_piece(token_id))  # type: ignore[attr-defined]
        return self._backend.id_to_piece(token_id)  # type: ignore[attr-defined]

    def encode_as_pieces(self, text: str) -> list[str]:
        if self.is_sentencepiece:
            return list(self._backend.encode_as_pieces(text))  # type: ignore[attr-defined]
        return self._backend.encode_as_pieces(text)  # type: ignore[attr-defined]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if self.is_sentencepiece:
            ids = list(self._backend.encode(text, out_type=int))  # type: ignore[attr-defined]
            if add_bos:
                ids.insert(0, self.bos_id)
            if add_eos:
                ids.append(self.eos_id)
            return ids
        return self._backend.encode(text, add_bos=add_bos, add_eos=add_eos)  # type: ignore[attr-defined]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        if self.is_sentencepiece:
            clean_ids = [
                int(i)
                for i in ids
                if not (skip_special_tokens and self.id_to_piece(int(i)) in self._special_set)
            ]
            return unicodedata.normalize("NFC", str(self._backend.decode(clean_ids)).strip())  # type: ignore[attr-defined]
        return self._backend.decode(ids, skip_special_tokens=skip_special_tokens)  # type: ignore[attr-defined]

    def export_vocab_json(self, path: str | Path) -> Path:
        """Export shared `vocab.json` usable directly by Browser WASM runtime."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not self.is_sentencepiece:
            return self._backend.export_vocab_json(out)  # type: ignore[attr-defined]

        size = self.vocab_size
        pieces = [str(self._backend.id_to_piece(i)) for i in range(size)]  # type: ignore[attr-defined]
        scores = [float(self._backend.get_score(i)) for i in range(size)]  # type: ignore[attr-defined]
        payload = {
            "version": 1,
            "backend": "sentencepiece",
            "model_type": self.config.model_type,
            "vocab_size": size,
            "pad_id": self.pad_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "unk_id": self.unk_id,
            "byte_fallback": self.config.byte_fallback,
            "split_digits": self.config.split_digits,
            "normalization_rule_name": self.config.normalization_rule_name,
            "special_tokens": list(CORE_SPECIAL_TOKENS) + list(self.config.user_defined_symbols),
            "config": self.config.to_dict(),
            "pieces": pieces,
            "scores": scores,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> Trans2VNTokenizer:
        p = Path(path)
        if p.suffix == ".model":
            if not SENTENCEPIECE_AVAILABLE:
                json_fallback = p.with_suffix(".vocab.json")
                if json_fallback.exists():
                    tok = SimpleSubwordTokenizer.load(json_fallback)
                    return cls(tok, is_sentencepiece=False, config=tok.config, model_path=json_fallback)
                raise RuntimeError("sentencepiece is not installed and no .vocab.json fallback found.")
            proc = _spm.SentencePieceProcessor()  # type: ignore[union-attr]
            proc.load(str(p))
            return cls(proc, is_sentencepiece=True, model_path=p)
        tok = SimpleSubwordTokenizer.load(p)
        return cls(tok, is_sentencepiece=False, config=tok.config, model_path=p)


def train_tokenizer(
    texts: Iterable[str],
    output_prefix: str | Path,
    config: TokenizerConfig | None = None,
    prefer_sentencepiece: bool = True,
) -> Trans2VNTokenizer:
    """Train a Unigram tokenizer (SentencePiece if installed, else SimpleSubwordTokenizer)
    and always export `<output_prefix>.vocab.json` for Browser WASM compatibility.
    """
    cfg = config or TokenizerConfig()
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    text_list = [t for t in texts if t and t.strip()]

    if prefer_sentencepiece and SENTENCEPIECE_AVAILABLE and text_list:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tmp:
            for line in text_list:
                tmp.write(line.replace("\n", " ") + "\n")
            tmp_path = Path(tmp.name)
        try:
            _spm.SentencePieceTrainer.train(  # type: ignore[union-attr]
                input=str(tmp_path),
                model_prefix=str(prefix),
                vocab_size=cfg.vocab_size,
                model_type=cfg.model_type,
                character_coverage=cfg.character_coverage,
                byte_fallback=cfg.byte_fallback,
                split_digits=cfg.split_digits,
                normalization_rule_name=cfg.normalization_rule_name,
                pad_id=PAD_ID,
                bos_id=BOS_ID,
                eos_id=EOS_ID,
                unk_id=UNK_ID,
                pad_piece=PAD_TOKEN,
                bos_piece=BOS_TOKEN,
                eos_piece=EOS_TOKEN,
                unk_piece=UNK_TOKEN,
                hard_vocab_limit=False,
                user_defined_symbols=",".join(cfg.user_defined_symbols),
            )
            model_file = Path(f"{prefix}.model")
            proc = _spm.SentencePieceProcessor()  # type: ignore[union-attr]
            proc.load(str(model_file))
            tok = Trans2VNTokenizer(proc, is_sentencepiece=True, config=cfg, model_path=model_file)
            tok.export_vocab_json(f"{prefix}.vocab.json")
            return tok
        finally:
            tmp_path.unlink(missing_ok=True)

    simple = SimpleSubwordTokenizer(config=cfg).train(text_list, config=cfg)
    vocab_path = Path(f"{prefix}.vocab.json")
    simple.export_vocab_json(vocab_path)
    return Trans2VNTokenizer(simple, is_sentencepiece=False, config=cfg, model_path=vocab_path)
