"""Pure NMT Deep-Encoder Shallow-Decoder (DESD) Transformer architecture.

Highlights (plans/02-model-and-training.md):
- Deep Encoder (6 layers) + Shallow Decoder (1-2 layers) for 3-5x faster CPU autoregressive decoding.
- 3-way tied embeddings (`src_emb == tgt_emb == lm_head`) for EN->VI (16k shared vocab).
- Asymmetric 2-way tying (`tgt_emb == lm_head`, `src_vocab=16k`, `tgt_vocab=8k-12k` pure VI)
  for JA->VI and ZH->VI so Softmax never wastes compute on CJK tokens.
- Pure-Python parameter & INT8 size estimator works WITHOUT PyTorch installed.
- When PyTorch is installed: full Pre-LN DESDTransformer with incremental KV-Cache,
  Greedy Decoding (`beam_size=1`) + repetition guard (`repetition_penalty=1.08`,
  `no_repeat_ngram_size=3`, `max_decoding_length = min(128, int(2.5*src_len)+10)`),
  plus ONNX/CoreML export wrappers (`EncoderWrapper`, `DecoderStepWrapper`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


@dataclass
class DESDConfig:
    """Configuration for Pure NMT DESD Transformer."""

    src_lang: str = "en"
    tgt_lang: str = "vi"
    src_vocab_size: int = 16000
    tgt_vocab_size: int = 16000
    tying_mode: str = "3way"  # "3way" (EN->VI), "asym_2way" (JA/ZH->VI), "none"
    d_model: int = 320
    n_heads: int = 5
    d_ff: int = 1280
    n_enc_layers: int = 6
    n_dec_layers: int = 2
    dropout: float = 0.1
    max_seq_len: int = 256
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    linear_bias: bool = False

    def __post_init__(self) -> None:
        if self.tying_mode not in ("3way", "asym_2way", "none"):
            raise ValueError(f"Unsupported tying_mode: {self.tying_mode!r}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_enc_layers < 1 or self.n_dec_layers < 1:
            raise ValueError("n_enc_layers and n_dec_layers must be >= 1")
        if self.tying_mode == "3way" and self.src_vocab_size != self.tgt_vocab_size:
            raise ValueError(
                f"3way tying requires src_vocab_size == tgt_vocab_size "
                f"(got {self.src_vocab_size} vs {self.tgt_vocab_size})"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def for_pair(cls, src_lang: str, profile: str = "sweet_spot") -> DESDConfig:
        """Create canonical DESD config for 'en', 'ja', or 'zh' -> 'vi'."""
        lang = src_lang.lower()
        if lang.startswith("zh"):
            lang = "zh"
        if lang not in ("en", "ja", "zh"):
            raise ValueError(f"Unsupported source language: {src_lang!r}")

        is_cjk = lang in ("ja", "zh")
        if profile == "ultra_light":
            return cls(
                src_lang=lang,
                tgt_lang="vi",
                src_vocab_size=16000,
                tgt_vocab_size=8000 if is_cjk else 16000,
                tying_mode="asym_2way" if is_cjk else "3way",
                d_model=256,
                n_heads=4,
                d_ff=1024,
                n_enc_layers=6,
                n_dec_layers=1,
            )
        if profile == "sweet_spot":
            return cls(
                src_lang=lang,
                tgt_lang="vi",
                src_vocab_size=16000,
                tgt_vocab_size=10000 if is_cjk else 16000,
                tying_mode="asym_2way" if is_cjk else "3way",
                d_model=320,
                n_heads=5,
                d_ff=1280,
                n_enc_layers=6,
                n_dec_layers=2,
            )
        raise ValueError(f"Unknown DESD profile: {profile!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_lang": self.src_lang,
            "tgt_lang": self.tgt_lang,
            "src_vocab_size": self.src_vocab_size,
            "tgt_vocab_size": self.tgt_vocab_size,
            "tying_mode": self.tying_mode,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "n_enc_layers": self.n_enc_layers,
            "n_dec_layers": self.n_dec_layers,
            "dropout": self.dropout,
            "max_seq_len": self.max_seq_len,
            "pad_id": self.pad_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "unk_id": self.unk_id,
            "linear_bias": self.linear_bias,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DESDConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclass
class DecodingConfig:
    """Fast Greedy Decoding (`beam_size=1`) with anti-repetition guards."""

    beam_size: int = 1
    repetition_penalty: float = 1.08
    no_repeat_ngram_size: int = 3
    max_length_cap: int = 128
    length_ratio: float = 2.5
    length_offset: int = 10

    def compute_max_decoding_length(self, src_len: int) -> int:
        """Compute bounded target length: min(128, int(2.5 * src_len) + 10)."""
        return max(1, min(self.max_length_cap, int(self.length_ratio * max(1, src_len)) + self.length_offset))


def estimate_param_count(cfg: DESDConfig) -> dict[str, int]:
    """Exact analytical parameter count breakdown (matches PyTorch `DESDTransformer` exactly).

    Runs in pure Python with zero PyTorch dependency so CI and configs can verify
    the 10M-19M parameter budget anywhere.
    """
    d = cfg.d_model
    ff = cfg.d_ff
    b = 1 if cfg.linear_bias else 0

    # Linear blocks
    attn_params = 4 * (d * d + b * d)
    ffn_params = (d * ff + b * ff) + (ff * d + b * d)
    ln_params = 2 * d  # weight + bias

    enc_layer_params = attn_params + ffn_params + 2 * ln_params
    encoder_total = cfg.n_enc_layers * enc_layer_params + ln_params  # + final norm

    dec_layer_params = 2 * attn_params + ffn_params + 3 * ln_params
    decoder_total = cfg.n_dec_layers * dec_layer_params + ln_params  # + final norm

    if cfg.tying_mode == "3way":
        emb_params = cfg.src_vocab_size * d
        lm_head_extra = 0
    elif cfg.tying_mode == "asym_2way":
        emb_params = (cfg.src_vocab_size + cfg.tgt_vocab_size) * d
        lm_head_extra = 0
    else:  # "none"
        emb_params = (cfg.src_vocab_size + cfg.tgt_vocab_size) * d
        lm_head_extra = cfg.tgt_vocab_size * d

    softmax_weights = cfg.tgt_vocab_size * d
    total = emb_params + lm_head_extra + encoder_total + decoder_total
    return {
        "embeddings": emb_params,
        "lm_head_extra": lm_head_extra,
        "encoder": encoder_total,
        "decoder": decoder_total,
        "softmax_weights": softmax_weights,
        "total": total,
    }


def estimate_int8_size_mb(cfg: DESDConfig, metadata_mb: float = 0.35) -> float:
    """Estimate quantized INT8 disk/RAM footprint in MiB (target: 10-20 MB)."""
    counts = estimate_param_count(cfg)
    d = cfg.d_model
    # LayerNorm parameters remain FP32 (4 bytes); linear/embedding weights quantized to INT8 (1 byte)
    ln_count = ((cfg.n_enc_layers * 2 + 1) + (cfg.n_dec_layers * 3 + 1)) * (2 * d)
    int8_count = max(0, counts["total"] - ln_count)
    # Add small scale factors (~0.5% of INT8 bytes)
    total_bytes = int8_count * 1.005 + ln_count * 4.0
    return round(total_bytes / (1024 * 1024) + metadata_mb, 2)


def _banned_ngram_tokens(generated: Sequence[int], ngram_size: int) -> set[int]:
    if ngram_size <= 0 or len(generated) < ngram_size - 1:
        return set()
    if ngram_size == 1:
        return set(generated)
    prefix = tuple(generated[-(ngram_size - 1) :])
    banned: set[int] = set()
    limit = len(generated) - ngram_size + 1
    for i in range(limit):
        if tuple(generated[i : i + ngram_size - 1]) == prefix:
            banned.add(int(generated[i + ngram_size - 1]))
    return banned


def apply_repetition_guard_scores(
    logits: Sequence[float],
    generated_ids: Sequence[int],
    repetition_penalty: float = 1.08,
    no_repeat_ngram_size: int = 3,
    exempt_ids: Sequence[int] = (),
) -> list[float]:
    """Pure-Python repetition penalty & no-repeat n-gram blocking on a 1D logit vector."""
    scores = [float(x) for x in logits]
    exempt = set(exempt_ids)
    if repetition_penalty > 1.0 and generated_ids:
        for tok in set(int(t) for t in generated_ids):
            if tok in exempt or not (0 <= tok < len(scores)):
                continue
            if scores[tok] > 0.0:
                scores[tok] /= repetition_penalty
            else:
                scores[tok] *= repetition_penalty

    if no_repeat_ngram_size > 0:
        for tok in _banned_ngram_tokens(generated_ids, no_repeat_ngram_size):
            if tok not in exempt and 0 <= tok < len(scores):
                scores[tok] = float("-inf")
    return scores


if TORCH_AVAILABLE:

    class SinusoidalPositionalEncoding(nn.Module):
        """Zero-parameter sinusoidal positional encoding supporting arbitrary start offset for KV-cache."""

        def __init__(self, d_model: int, max_len: int = 512) -> None:
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

        def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
            seq_len = x.size(1)
            return x + self.pe[:, offset : offset + seq_len].to(dtype=x.dtype)

    class MultiHeadAttention(nn.Module):
        """Multi-head attention supporting both self-attention and cross-attention with KV-Cache."""

        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, bias: bool = False) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.q_proj = nn.Linear(d_model, d_model, bias=bias)
            self.k_proj = nn.Linear(d_model, d_model, bias=bias)
            self.v_proj = nn.Linear(d_model, d_model, bias=bias)
            self.out_proj = nn.Linear(d_model, d_model, bias=bias)
            self.dropout = nn.Dropout(dropout)

        def _shape(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            return x.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        def forward(
            self,
            query: torch.Tensor,
            key_value: torch.Tensor,
            key_padding_mask: torch.Tensor | None = None,
            is_causal: bool = False,
            past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
            use_cache: bool = False,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
            q = self._shape(self.q_proj(query))
            if past_kv is not None and key_value is not query:
                # Cross-attention cache reuse (K, V computed once from encoder memory)
                k, v = past_kv
            else:
                k = self._shape(self.k_proj(key_value))
                v = self._shape(self.v_proj(key_value))
                if past_kv is not None and key_value is query:
                    k = torch.cat([past_kv[0], k], dim=2)
                    v = torch.cat([past_kv[1], v], dim=2)

            present_kv = (k, v) if use_cache else None
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale

            q_len = q.size(2)
            k_len = k.size(2)
            if is_causal and q_len > 1:
                causal = torch.triu(torch.ones((q_len, k_len), device=query.device, dtype=torch.bool), diagonal=1 + (k_len - q_len))
                scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))

            if key_padding_mask is not None:
                # key_padding_mask: [B, K] where True marks PAD positions
                scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

            attn = F.softmax(scores, dim=-1)
            attn = self.dropout(attn)
            out = torch.matmul(attn, v)
            out = out.transpose(1, 2).contiguous().view(query.size(0), q_len, self.d_model)
            return self.out_proj(out), present_kv

    class PreLNEncoderLayer(nn.Module):
        def __init__(self, cfg: DESDConfig) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(cfg.d_model)
            self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, bias=cfg.linear_bias)
            self.norm2 = nn.LayerNorm(cfg.d_model)
            self.ffn_in = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.linear_bias)
            self.ffn_out = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.linear_bias)
            self.dropout = nn.Dropout(cfg.dropout)

        def forward(self, x: torch.Tensor, src_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
            h, _ = self.self_attn(self.norm1(x), self.norm1(x), key_padding_mask=src_padding_mask)
            x = x + self.dropout(h)
            h2 = self.ffn_out(self.dropout(F.gelu(self.ffn_in(self.norm2(x)))))
            return x + self.dropout(h2)

    class PreLNDecoderLayer(nn.Module):
        def __init__(self, cfg: DESDConfig) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(cfg.d_model)
            self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, bias=cfg.linear_bias)
            self.norm2 = nn.LayerNorm(cfg.d_model)
            self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, bias=cfg.linear_bias)
            self.norm3 = nn.LayerNorm(cfg.d_model)
            self.ffn_in = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.linear_bias)
            self.ffn_out = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.linear_bias)
            self.dropout = nn.Dropout(cfg.dropout)

        def forward(
            self,
            x: torch.Tensor,
            memory: torch.Tensor,
            src_padding_mask: torch.Tensor | None = None,
            tgt_padding_mask: torch.Tensor | None = None,
            past_self_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
            past_cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
            use_cache: bool = False,
        ) -> tuple[
            torch.Tensor,
            tuple[torch.Tensor, torch.Tensor] | None,
            tuple[torch.Tensor, torch.Tensor] | None,
        ]:
            q1 = self.norm1(x)
            h1, new_self_kv = self.self_attn(
                q1,
                q1,
                key_padding_mask=tgt_padding_mask,
                is_causal=True,
                past_kv=past_self_kv,
                use_cache=use_cache,
            )
            x = x + self.dropout(h1)

            q2 = self.norm2(x)
            h2, new_cross_kv = self.cross_attn(
                q2,
                memory,
                key_padding_mask=src_padding_mask,
                is_causal=False,
                past_kv=past_cross_kv,
                use_cache=use_cache,
            )
            x = x + self.dropout(h2)

            h3 = self.ffn_out(self.dropout(F.gelu(self.ffn_in(self.norm3(x)))))
            x = x + self.dropout(h3)
            return x, new_self_kv, new_cross_kv

    class DESDTransformer(nn.Module):
        """Pure NMT Deep-Encoder Shallow-Decoder Transformer with KV-Cache & Asymmetric/3-Way Tying."""

        def __init__(self, cfg: DESDConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.embed_scale = math.sqrt(cfg.d_model)
            self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, max_len=max(512, cfg.max_seq_len * 2))
            self.dropout = nn.Dropout(cfg.dropout)

            self.src_emb = nn.Embedding(cfg.src_vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
            if cfg.tying_mode == "3way":
                self.tgt_emb = self.src_emb
            else:
                self.tgt_emb = nn.Embedding(cfg.tgt_vocab_size, cfg.d_model, padding_idx=cfg.pad_id)

            self.encoder_layers = nn.ModuleList([PreLNEncoderLayer(cfg) for _ in range(cfg.n_enc_layers)])
            self.encoder_norm = nn.LayerNorm(cfg.d_model)

            self.decoder_layers = nn.ModuleList([PreLNDecoderLayer(cfg) for _ in range(cfg.n_dec_layers)])
            self.decoder_norm = nn.LayerNorm(cfg.d_model)

            self.lm_head = nn.Linear(cfg.d_model, cfg.tgt_vocab_size, bias=False)
            if cfg.tying_mode in ("3way", "asym_2way"):
                self.lm_head.weight = self.tgt_emb.weight

            self._init_weights()

        def _init_weights(self) -> None:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    nn.init.normal_(m.weight, mean=0.0, std=self.cfg.d_model**-0.5)
                    if m.padding_idx is not None:
                        with torch.no_grad():
                            m.weight[m.padding_idx].zero_()

        def encode(self, src_ids: torch.Tensor, src_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
            if src_padding_mask is None:
                src_padding_mask = src_ids.eq(self.cfg.pad_id)
            x = self.dropout(self.pos_enc(self.src_emb(src_ids) * self.embed_scale, offset=0))
            for layer in self.encoder_layers:
                x = layer(x, src_padding_mask=src_padding_mask)
            return self.encoder_norm(x)

        def decode_step(
            self,
            tgt_ids: torch.Tensor,
            memory: torch.Tensor,
            src_padding_mask: torch.Tensor | None = None,
            tgt_padding_mask: torch.Tensor | None = None,
            past_kv: list[tuple[tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]] | None = None,
            use_cache: bool = True,
        ) -> tuple[
            torch.Tensor,
            list[tuple[tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]],
        ]:
            offset = 0
            if past_kv and past_kv[0][0] is not None:
                offset = past_kv[0][0][0].size(2)
            x = self.dropout(self.pos_enc(self.tgt_emb(tgt_ids) * self.embed_scale, offset=offset))
            next_kv: list[
                tuple[tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]
            ] = []
            for idx, layer in enumerate(self.decoder_layers):
                p_self = past_kv[idx][0] if past_kv is not None else None
                p_cross = past_kv[idx][1] if past_kv is not None else None
                x, n_self, n_cross = layer(
                    x,
                    memory,
                    src_padding_mask=src_padding_mask,
                    tgt_padding_mask=tgt_padding_mask,
                    past_self_kv=p_self,
                    past_cross_kv=p_cross,
                    use_cache=use_cache,
                )
                next_kv.append((n_self, n_cross))
            logits = self.lm_head(self.decoder_norm(x))
            return logits, next_kv

        def forward(
            self,
            src_ids: torch.Tensor,
            tgt_ids: torch.Tensor,
            src_padding_mask: torch.Tensor | None = None,
            tgt_padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if src_padding_mask is None:
                src_padding_mask = src_ids.eq(self.cfg.pad_id)
            if tgt_padding_mask is None:
                tgt_padding_mask = tgt_ids.eq(self.cfg.pad_id)
            memory = self.encode(src_ids, src_padding_mask=src_padding_mask)
            logits, _ = self.decode_step(
                tgt_ids,
                memory,
                src_padding_mask=src_padding_mask,
                tgt_padding_mask=tgt_padding_mask,
                past_kv=None,
                use_cache=False,
            )
            return logits

        @torch.no_grad()
        def greedy_decode(
            self,
            src_ids: torch.Tensor,
            decoding_cfg: DecodingConfig | None = None,
        ) -> list[list[int]]:
            """Fast Greedy Decoding (beam_size=1) with incremental KV-Cache and anti-repetition guard."""
            dcfg = decoding_cfg or DecodingConfig()
            self.eval()
            device = src_ids.device
            bsz, src_len = src_ids.shape
            src_padding_mask = src_ids.eq(self.cfg.pad_id)
            memory = self.encode(src_ids, src_padding_mask=src_padding_mask)

            max_len = dcfg.compute_max_decoding_length(src_len)
            cur_tokens = torch.full((bsz, 1), self.cfg.bos_id, dtype=torch.long, device=device)
            generated: list[list[int]] = [[self.cfg.bos_id] for _ in range(bsz)]
            finished = [False] * bsz
            past_kv = None

            for _ in range(max_len):
                logits, past_kv = self.decode_step(
                    cur_tokens,
                    memory,
                    src_padding_mask=src_padding_mask,
                    tgt_padding_mask=None,
                    past_kv=past_kv,
                    use_cache=True,
                )
                step_logits = logits[:, -1, :]
                next_ids: list[int] = []
                for b in range(bsz):
                    if finished[b]:
                        next_ids.append(self.cfg.eos_id)
                        continue
                    row = step_logits[b].tolist()
                    guarded = apply_repetition_guard_scores(
                        row,
                        generated[b],
                        repetition_penalty=dcfg.repetition_penalty,
                        no_repeat_ngram_size=dcfg.no_repeat_ngram_size,
                        exempt_ids=(self.cfg.pad_id, self.cfg.bos_id, self.cfg.eos_id),
                    )
                    guarded[self.cfg.pad_id] = float("-inf")
                    tok = int(max(range(len(guarded)), key=guarded.__getitem__))
                    next_ids.append(tok)
                    generated[b].append(tok)
                    if tok == self.cfg.eos_id:
                        finished[b] = True

                if all(finished):
                    break
                cur_tokens = torch.tensor(next_ids, dtype=torch.long, device=device).unsqueeze(1)

            return generated

    class EncoderWrapper(nn.Module):
        """ONNX / CoreML export wrapper for the DESD Encoder."""

        def __init__(self, model: DESDTransformer) -> None:
            super().__init__()
            self.model = model

        def forward(self, src_ids: torch.Tensor, src_padding_mask: torch.Tensor) -> torch.Tensor:
            return self.model.encode(src_ids, src_padding_mask=src_padding_mask)

    class DecoderStepWrapper(nn.Module):
        """ONNX / CoreML export wrapper for a single autoregressive DESD Decoder step with KV-Cache."""

        def __init__(self, model: DESDTransformer) -> None:
            super().__init__()
            self.model = model

        def forward(
            self,
            tgt_ids: torch.Tensor,
            memory: torch.Tensor,
            src_padding_mask: torch.Tensor,
            *flat_past_kv: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            n_layers = self.model.cfg.n_dec_layers
            past_kv = None
            if len(flat_past_kv) == n_layers * 4:
                past_kv = []
                for i in range(n_layers):
                    base = i * 4
                    p_self = (flat_past_kv[base], flat_past_kv[base + 1])
                    p_cross = (flat_past_kv[base + 2], flat_past_kv[base + 3])
                    past_kv.append((p_self, p_cross))

            logits, present_kv = self.model.decode_step(
                tgt_ids,
                memory,
                src_padding_mask=src_padding_mask,
                tgt_padding_mask=None,
                past_kv=past_kv,
                use_cache=True,
            )
            flat_out: list[torch.Tensor] = [logits]
            for s_kv, c_kv in present_kv:
                assert s_kv is not None and c_kv is not None
                flat_out.extend([s_kv[0], s_kv[1], c_kv[0], c_kv[1]])
            return tuple(flat_out)
