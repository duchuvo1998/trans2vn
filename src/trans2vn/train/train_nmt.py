"""Custom training & incremental fine-tuning (`--resume-from`) for Pure NMT DESD / OPUS-MT.

Features:
- Loads YAML configs (`configs/train_pc_low_vram.yaml`, `configs/train_desd_student.yaml`).
- Canonical data pipeline from `src/trans2vn/data/`:
    * OpenCC Traditional->Simplified Chinese & Vietnamese Unicode NFC normalization
    * Register auto-tagging + Tag Dropout (`<reg:auto>`)
    * Sliding-window context packing (`<dom:...><reg:...><spk:...><prev>...<cur>...<next>...`)
    * Replay mixing (20-30% general data) during incremental domain fine-tuning
- OOM-proof `DynamicTokenBatcher` + Gradient Accumulation + `AtomicCheckpointManager` + `OSWakeLock`.
- Evaluates `chrF++` via `sacrebleu` when installed, or accurate pure-Python `compute_chrf_pp` fallback.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

from trans2vn.data.dataset import (
    TranslationPair,
    deduplicate_pairs,
    filter_pair_quality,
    load_pairs,
)
from trans2vn.data.normalize import normalize_vietnamese_nfc
from trans2vn.data.pronoun_tagger import annotate_dialogue_registers, pack_context_window
from trans2vn.model.desd_transformer import DESDConfig, TORCH_AVAILABLE
from trans2vn.model.tokenizer import TokenizerConfig, Trans2VNTokenizer, train_tokenizer
from trans2vn.train.hardware import (
    AtomicCheckpointManager,
    DynamicTokenBatcher,
    NaNGuard,
    OSWakeLock,
    detect_hardware,
    maybe_empty_device_cache,
)

try:
    import sacrebleu as _sacrebleu  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    _sacrebleu = None

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

_RE_WORD_SPLIT = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _extract_ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_chrf_pp(
    hypotheses: Sequence[str],
    references: Sequence[str],
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
) -> float:
    """Compute corpus chrF++ score (0.0 .. 100.0).

    Uses `sacrebleu.metrics.CHRF(word_order=2)` when available, otherwise uses a pure-Python
    implementation over NFC-normalized strings (char n-grams 1..6 + word n-grams 1..2, beta=2).
    """
    if len(hypotheses) != len(references):
        raise ValueError(f"Mismatched length: {len(hypotheses)} hypotheses vs {len(references)} references")
    if not hypotheses:
        return 0.0

    norm_hyps = [normalize_vietnamese_nfc(h) for h in hypotheses]
    norm_refs = [normalize_vietnamese_nfc(r) for r in references]

    if _sacrebleu is not None:
        metric = _sacrebleu.metrics.CHRF(char_order=char_order, word_order=word_order, beta=beta)
        return round(float(metric.corpus_score(norm_hyps, [norm_refs]).score), 4)

    # Pure-Python corpus chrF++ fallback
    beta_sq = beta * beta
    order_scores: list[float] = []

    # Character n-grams (whitespace stripped as in standard chrF)
    char_hyps = [list(h.replace(" ", "")) for h in norm_hyps]
    char_refs = [list(r.replace(" ", "")) for r in norm_refs]
    for n in range(1, char_order + 1):
        matches = 0
        hyp_total = 0
        ref_total = 0
        for hc, rc in zip(char_hyps, char_refs):
            h_ng = _extract_ngrams(hc, n)
            r_ng = _extract_ngrams(rc, n)
            hyp_total += sum(h_ng.values())
            ref_total += sum(r_ng.values())
            matches += sum((h_ng & r_ng).values())
        if hyp_total == 0 or ref_total == 0 or matches == 0:
            order_scores.append(0.0)
        else:
            p = matches / hyp_total
            r = matches / ref_total
            order_scores.append((1.0 + beta_sq) * p * r / (beta_sq * p + r))

    # Word n-grams (chrF++)
    word_hyps = [_RE_WORD_SPLIT.findall(h) for h in norm_hyps]
    word_refs = [_RE_WORD_SPLIT.findall(r) for r in norm_refs]
    for n in range(1, word_order + 1):
        matches = 0
        hyp_total = 0
        ref_total = 0
        for hw, rw in zip(word_hyps, word_refs):
            h_ng = _extract_ngrams(hw, n)
            r_ng = _extract_ngrams(rw, n)
            hyp_total += sum(h_ng.values())
            ref_total += sum(r_ng.values())
            matches += sum((h_ng & r_ng).values())
        if hyp_total == 0 or ref_total == 0 or matches == 0:
            order_scores.append(0.0)
        else:
            p = matches / hyp_total
            r = matches / ref_total
            order_scores.append((1.0 + beta_sq) * p * r / (beta_sq * p + r))

    if not order_scores:
        return 0.0
    return round(100.0 * sum(order_scores) / len(order_scores), 4)


@dataclass
class TrainConfig:
    """Unified training configuration loaded from YAML."""

    run_name: str = "trans2vn_desd"
    src_lang: str = "en"
    tgt_lang: str = "vi"
    train_data: str = "data/sample/train.jsonl"
    valid_data: str = "data/sample/valid.jsonl"
    replay_data: str | None = None
    replay_mix_ratio: float = 0.25
    output_dir: str = "artifacts/checkpoints"
    model: DESDConfig = field(default_factory=lambda: DESDConfig.for_pair("en", "sweet_spot"))
    max_tokens: int = 2048
    max_sentences: int = 128
    grad_accum: int = 16
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    warmup_steps: int = 400
    label_smoothing: float = 0.1
    max_epochs: int = 3
    max_steps: int = 1000
    eval_every_steps: int = 100
    save_every_steps: int = 100
    last_k_checkpoints: int = 2
    tag_dropout: float = 0.25
    max_prev_context: int = 3
    seed: int = 42
    wake_lock: bool = True
    device: str | None = None
    precision: str | None = None
    max_delta_chrf: float = 0.5


def load_train_config(yaml_path: str | Path, src_lang_override: str | None = None) -> TrainConfig:
    """Load training config from YAML (supports pair-specific `pair_profiles` in DESD config)."""
    raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    src_lang = (src_lang_override or raw.get("src_lang") or "en").lower()
    if src_lang.startswith("zh"):
        src_lang = "zh"

    model_dict = dict(raw.get("model", {}))
    pair_profiles = raw.get("pair_profiles", {})
    if src_lang in pair_profiles:
        model_dict.update(pair_profiles[src_lang])
    model_dict.setdefault("src_lang", src_lang)
    model_dict.setdefault("tgt_lang", raw.get("tgt_lang", "vi"))
    model_cfg = DESDConfig.from_dict(model_dict)

    train_sec = raw.get("training", raw)
    data_sec = raw.get("data", raw)
    gate_sec = raw.get("quality_gate", raw)

    return TrainConfig(
        run_name=str(raw.get("run_name", f"trans2vn_{src_lang}_vi")),
        src_lang=src_lang,
        tgt_lang=str(raw.get("tgt_lang", "vi")),
        train_data=str(data_sec.get("train_data", "data/sample/train.jsonl")),
        valid_data=str(data_sec.get("valid_data", "data/sample/valid.jsonl")),
        replay_data=data_sec.get("replay_data"),
        replay_mix_ratio=float(data_sec.get("replay_mix_ratio", 0.25)),
        output_dir=str(train_sec.get("output_dir", f"artifacts/checkpoints/{src_lang}_vi")),
        model=model_cfg,
        max_tokens=int(train_sec.get("max_tokens", 2048)),
        max_sentences=int(train_sec.get("max_sentences", 128)),
        grad_accum=int(train_sec.get("grad_accum", 16)),
        learning_rate=float(train_sec.get("learning_rate", 5e-4)),
        weight_decay=float(train_sec.get("weight_decay", 0.01)),
        warmup_steps=int(train_sec.get("warmup_steps", 400)),
        label_smoothing=float(train_sec.get("label_smoothing", 0.1)),
        max_epochs=int(train_sec.get("max_epochs", 3)),
        max_steps=int(train_sec.get("max_steps", 1000)),
        eval_every_steps=int(train_sec.get("eval_every_steps", 100)),
        save_every_steps=int(train_sec.get("save_every_steps", 100)),
        last_k_checkpoints=int(train_sec.get("last_k_checkpoints", 2)),
        tag_dropout=float(data_sec.get("tag_dropout", 0.25)),
        max_prev_context=int(data_sec.get("max_prev_context", 3)),
        seed=int(train_sec.get("seed", 42)),
        wake_lock=bool(train_sec.get("wake_lock", True)),
        device=train_sec.get("device"),
        precision=train_sec.get("precision"),
        max_delta_chrf=float(gate_sec.get("max_delta_chrf", 0.5)),
    )


@dataclass
class EncodedExample:
    src_text: str
    tgt_text: str
    src_ids: list[int]
    tgt_ids: list[int]


def prepare_training_examples(
    pairs: Sequence[TranslationPair],
    src_tokenizer: Trans2VNTokenizer,
    tgt_tokenizer: Trans2VNTokenizer,
    tag_dropout: float = 0.25,
    max_prev_context: int = 3,
    seed: int = 42,
    apply_register_dropout: bool = True,
) -> list[EncodedExample]:
    """Apply register auto-tagging, Tag Dropout, sliding-window context packing, and tokenization."""
    if not pairs:
        return []

    auto_regs = annotate_dialogue_registers(
        [p.tgt for p in pairs],
        default_register="auto",
        inherit_window=3,
        dropout_rate=tag_dropout if apply_register_dropout else 0.0,
        seed=seed,
    )
    rng = random.Random(seed)
    examples: list[EncodedExample] = []

    for idx, pair in enumerate(pairs):
        reg = pair.register if pair.register and pair.register != "auto" else auto_regs[idx]
        if apply_register_dropout and reg != "auto" and rng.random() < tag_dropout:
            reg = "auto"

        packed_src = pack_context_window(
            cur_text=pair.src,
            prev_texts=pair.prev,
            next_text=pair.next_text,
            domain=pair.domain,
            register=reg,
            speaker=pair.speaker,
            max_prev=max_prev_context,
        )
        src_ids = src_tokenizer.encode(packed_src, add_bos=False, add_eos=True)
        tgt_ids = tgt_tokenizer.encode(pair.tgt, add_bos=True, add_eos=True)
        examples.append(EncodedExample(src_text=packed_src, tgt_text=pair.tgt, src_ids=src_ids, tgt_ids=tgt_ids))

    return examples


def _mix_replay_pairs(
    primary: list[TranslationPair],
    replay_path: str | None,
    src_lang: str,
    mix_ratio: float,
    seed: int,
) -> list[TranslationPair]:
    if not replay_path or mix_ratio <= 0.0 or not Path(replay_path).exists():
        return primary
    replay = filter_pair_quality(deduplicate_pairs(load_pairs(replay_path, src_lang_filter=src_lang)))
    if not replay:
        return primary
    target_replay = max(1, int(len(primary) * mix_ratio / max(1e-6, 1.0 - mix_ratio)))
    rng = random.Random(seed)
    sampled = [rng.choice(replay) for _ in range(target_replay)]
    combined = list(primary) + sampled
    rng.shuffle(combined)
    return combined


def _pad_batch_2d(seqs: Sequence[Sequence[int]], pad_id: int) -> list[list[int]]:
    max_len = max((len(s) for s in seqs), default=1)
    return [list(s) + [pad_id] * (max_len - len(s)) for s in seqs]


def _compute_lr(step: int, base_lr: float, warmup_steps: int, max_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
    return base_lr * max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))


def run_training(
    cfg: TrainConfig,
    resume_from: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run custom training or incremental fine-tuning with atomic auto-resume.

    Executes real PyTorch training when `torch` is installed and `not dry_run`,
    or runs a complete data + batching + checkpoint + chrF++ dry-run pipeline otherwise.
    """
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware(override_device=cfg.device, override_precision=cfg.precision)

    # 1. Load & canonicalize datasets via src/trans2vn/data/
    train_pairs = filter_pair_quality(
        deduplicate_pairs(load_pairs(cfg.train_data, src_lang_filter=cfg.src_lang))
    )
    valid_pairs = filter_pair_quality(
        deduplicate_pairs(load_pairs(cfg.valid_data, src_lang_filter=cfg.src_lang))
    )
    if not train_pairs:
        raise ValueError(f"No training pairs found for src_lang={cfg.src_lang!r} in {cfg.train_data}")

    if resume_from and cfg.replay_data:
        train_pairs = _mix_replay_pairs(
            train_pairs, cfg.replay_data, cfg.src_lang, cfg.replay_mix_ratio, cfg.seed
        )

    # 2. Build / load tokenizers (3-way shared for EN, separate Asymmetric src/tgt for JA/ZH)
    tok_dir = out_dir / "tokenizer"
    if cfg.model.tying_mode == "3way":
        corpus = [p.src for p in train_pairs] + [p.tgt for p in train_pairs]
        src_tok = train_tokenizer(
            corpus,
            tok_dir / f"spm_{cfg.src_lang}_vi",
            config=TokenizerConfig(vocab_size=cfg.model.src_vocab_size),
        )
        tgt_tok = src_tok
    else:
        src_tok = train_tokenizer(
            [p.src for p in train_pairs],
            tok_dir / f"spm_{cfg.src_lang}_src",
            config=TokenizerConfig(vocab_size=cfg.model.src_vocab_size),
        )
        tgt_tok = train_tokenizer(
            [p.tgt for p in train_pairs],
            tok_dir / "spm_vi_tgt",
            config=TokenizerConfig(vocab_size=cfg.model.tgt_vocab_size),
        )

    train_examples = prepare_training_examples(
        train_pairs,
        src_tok,
        tgt_tok,
        tag_dropout=cfg.tag_dropout,
        max_prev_context=cfg.max_prev_context,
        seed=cfg.seed,
        apply_register_dropout=True,
    )
    valid_examples = prepare_training_examples(
        valid_pairs or train_pairs[: min(8, len(train_pairs))],
        src_tok,
        tgt_tok,
        tag_dropout=0.0,
        max_prev_context=cfg.max_prev_context,
        seed=cfg.seed,
        apply_register_dropout=False,
    )

    batcher = DynamicTokenBatcher(
        train_examples,
        length_fn=lambda ex: (len(ex.src_ids), len(ex.tgt_ids)),
        max_tokens=cfg.max_tokens,
        max_sentences=cfg.max_sentences,
        shuffle=True,
        seed=cfg.seed,
    )

    ckpt_mgr = AtomicCheckpointManager(
        out_dir / "checkpoints",
        last_k=cfg.last_k_checkpoints,
        serialization="torch" if (TORCH_AVAILABLE and not dry_run) else "pickle",
    )

    # Restore resume state if requested or auto-resume from existing latest checkpoint
    start_step = 0
    start_epoch = 0
    start_batch_idx = 0
    best_chrf = -1.0
    resumed_state: dict[str, Any] | None = None

    if resume_from is not None:
        p = Path(resume_from)
        if p.is_dir():
            resumed_state = AtomicCheckpointManager(p).load_latest()
        elif p.exists():
            resumed_state = ckpt_mgr.load_path(p)
    else:
        resumed_state = ckpt_mgr.load_latest()

    if resumed_state is not None:
        start_step = int(resumed_state.get("step", 0))
        start_epoch = int(resumed_state.get("epoch", 0))
        start_batch_idx = int(resumed_state.get("dataloader_pos", 0))
        best_chrf = float(resumed_state.get("best_metric", -1.0))

    nan_guard = NaNGuard(initial_precision=hw.precision)

    with OSWakeLock(reason=f"trans2vn train {cfg.run_name}", enabled=cfg.wake_lock) as wake:
        if dry_run or not TORCH_AVAILABLE:
            step = start_step
            batches_seen = 0
            for epoch in range(start_epoch, cfg.max_epochs):
                b_start = start_batch_idx if epoch == start_epoch else 0
                for b_idx, batch in batcher.iter_batches(epoch=epoch, start_batch_idx=b_start):
                    batches_seen += 1
                    step += 1
                    if step % max(1, cfg.save_every_steps) == 0 or step >= cfg.max_steps:
                        ckpt_mgr.save(
                            step=step,
                            state={
                                "step": step,
                                "epoch": epoch,
                                "dataloader_pos": b_idx + 1,
                                "best_metric": best_chrf,
                                "model_config": cfg.model.to_dict(),
                                "rng_state": random.getstate(),
                            },
                            metric=best_chrf,
                            is_best=False,
                        )
                    if step >= cfg.max_steps:
                        break
                if step >= cfg.max_steps:
                    break

            # Evaluate baseline chrF++ using tokenizer round-trip on validation targets
            val_refs = [ex.tgt_text for ex in valid_examples]
            val_hyps = [tgt_tok.decode(ex.tgt_ids, skip_special_tokens=True) for ex in valid_examples]
            val_chrf = compute_chrf_pp(val_hyps, val_refs)
            is_best = val_chrf > best_chrf
            if is_best:
                best_chrf = val_chrf
            ckpt_path = ckpt_mgr.save(
                step=step,
                state={
                    "step": step,
                    "epoch": cfg.max_epochs,
                    "dataloader_pos": 0,
                    "best_metric": best_chrf,
                    "model_config": cfg.model.to_dict(),
                    "rng_state": random.getstate(),
                },
                metric=val_chrf,
                is_best=is_best,
            )
            summary = {
                "mode": "dry_run" if dry_run else "no_torch_fallback",
                "hardware": hw.to_dict(),
                "wake_lock_backend": wake.backend,
                "train_examples": len(train_examples),
                "valid_examples": len(valid_examples),
                "batches_processed": batches_seen,
                "final_step": step,
                "valid_chrf_pp": val_chrf,
                "best_chrf_pp": best_chrf,
                "latest_checkpoint": str(ckpt_path),
            }
            (out_dir / "train_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return summary

        # Full PyTorch Training Loop
        from trans2vn.model.desd_transformer import DESDTransformer, DecodingConfig

        torch.manual_seed(cfg.seed)
        # Align vocab sizes with trained tokenizer
        model_cfg = DESDConfig.from_dict(cfg.model.to_dict())
        if model_cfg.tying_mode == "3way":
            model_cfg.src_vocab_size = max(model_cfg.src_vocab_size, src_tok.vocab_size)
            model_cfg.tgt_vocab_size = model_cfg.src_vocab_size
        else:
            model_cfg.src_vocab_size = max(model_cfg.src_vocab_size, src_tok.vocab_size)
            model_cfg.tgt_vocab_size = max(model_cfg.tgt_vocab_size, tgt_tok.vocab_size)

        device = torch.device(hw.device)
        model = DESDTransformer(model_cfg).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay, betas=(0.9, 0.98)
        )
        scaler = torch.amp.GradScaler("cuda", enabled=hw.use_grad_scaler) if hw.device == "cuda" else None

        if resumed_state is not None:
            if "model_state" in resumed_state:
                model.load_state_dict(resumed_state["model_state"])
            if "optimizer_state" in resumed_state:
                optimizer.load_state_dict(resumed_state["optimizer_state"])

        step = start_step
        micro_step = 0
        last_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for epoch in range(start_epoch, cfg.max_epochs):
            model.train()
            b_start = start_batch_idx if epoch == start_epoch else 0
            for b_idx, batch in batcher.iter_batches(epoch=epoch, start_batch_idx=b_start):
                src_tensor = torch.tensor(
                    _pad_batch_2d([ex.src_ids for ex in batch], src_tok.pad_id),
                    dtype=torch.long,
                    device=device,
                )
                tgt_full = torch.tensor(
                    _pad_batch_2d([ex.tgt_ids for ex in batch], tgt_tok.pad_id),
                    dtype=torch.long,
                    device=device,
                )
                tgt_in = tgt_full[:, :-1]
                tgt_labels = tgt_full[:, 1:]

                amp_enabled = nan_guard.active_precision in ("bf16", "fp16") and hw.device in ("cuda", "mps")
                amp_dtype = torch.bfloat16 if nan_guard.active_precision == "bf16" else torch.float16

                with torch.autocast(device_type=hw.device, dtype=amp_dtype, enabled=amp_enabled):
                    logits = model(src_tensor, tgt_in)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        tgt_labels.reshape(-1),
                        ignore_index=tgt_tok.pad_id,
                        label_smoothing=cfg.label_smoothing,
                    )
                    scaled_loss = loss / float(max(1, cfg.grad_accum))

                loss_val = float(loss.detach().item())
                if not nan_guard.check_loss(loss_val):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if scaler is not None and scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                micro_step += 1
                last_loss = loss_val

                if micro_step % max(1, cfg.grad_accum) == 0:
                    lr = _compute_lr(step, cfg.learning_rate, cfg.warmup_steps, cfg.max_steps)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr

                    if scaler is not None and scaler.is_enabled():
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    maybe_empty_device_cache(hw, step)

                    if step % max(1, cfg.save_every_steps) == 0 or step >= cfg.max_steps:
                        val_chrf = _evaluate_torch_model(model, valid_examples, src_tok, tgt_tok, device)
                        is_best = val_chrf > best_chrf
                        if is_best:
                            best_chrf = val_chrf
                        ckpt_mgr.save(
                            step=step,
                            state={
                                "step": step,
                                "epoch": epoch,
                                "dataloader_pos": b_idx + 1,
                                "best_metric": best_chrf,
                                "model_config": model_cfg.to_dict(),
                                "model_state": model.state_dict(),
                                "optimizer_state": optimizer.state_dict(),
                                "rng_state": random.getstate(),
                            },
                            metric=val_chrf,
                            is_best=is_best,
                        )
                        model.train()

                    if step >= cfg.max_steps:
                        break
            if step >= cfg.max_steps:
                break

        final_chrf = _evaluate_torch_model(model, valid_examples, src_tok, tgt_tok, device)
        is_best = final_chrf > best_chrf
        if is_best:
            best_chrf = final_chrf
        final_ckpt = ckpt_mgr.save(
            step=step,
            state={
                "step": step,
                "epoch": cfg.max_epochs,
                "dataloader_pos": 0,
                "best_metric": best_chrf,
                "model_config": model_cfg.to_dict(),
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "rng_state": random.getstate(),
            },
            metric=final_chrf,
            is_best=is_best,
        )
        summary = {
            "mode": "pytorch",
            "hardware": hw.to_dict(),
            "active_precision": nan_guard.active_precision,
            "fell_back_to_fp32": nan_guard.fell_back_to_fp32,
            "wake_lock_backend": wake.backend,
            "train_examples": len(train_examples),
            "valid_examples": len(valid_examples),
            "final_step": step,
            "last_loss": round(last_loss, 4),
            "valid_chrf_pp": final_chrf,
            "best_chrf_pp": best_chrf,
            "latest_checkpoint": str(final_ckpt),
        }
        (out_dir / "train_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary


def _evaluate_torch_model(
    model: Any,
    valid_examples: Sequence[EncodedExample],
    src_tok: Trans2VNTokenizer,
    tgt_tok: Trans2VNTokenizer,
    device: Any,
) -> float:
    from trans2vn.model.desd_transformer import DecodingConfig

    model.eval()
    hyps: list[str] = []
    refs: list[str] = []
    dcfg = DecodingConfig()
    for ex in valid_examples:
        src_t = torch.tensor([ex.src_ids], dtype=torch.long, device=device)
        out_ids = model.greedy_decode(src_t, decoding_cfg=dcfg)[0]
        hyps.append(tgt_tok.decode(out_ids, skip_special_tokens=True))
        refs.append(ex.tgt_text)
    return compute_chrf_pp(hyps, refs)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or incrementally fine-tune trans2vn Pure NMT model.")
    parser.add_argument("--config", type=str, default="configs/train_desd_student.yaml", help="YAML config path")
    parser.add_argument("--src-lang", type=str, default=None, choices=["en", "ja", "zh"], help="Source language")
    parser.add_argument("--train-data", type=str, default=None, help="Override training dataset path")
    parser.add_argument("--valid-data", type=str, default=None, help="Override validation dataset path")
    parser.add_argument("--output-dir", type=str, default=None, help="Override checkpoint output directory")
    parser.add_argument("--resume-from", type=str, default=None, help="Checkpoint file or directory to resume/fine-tune")
    parser.add_argument("--device", type=str, default=None, help="Force device (cuda|mps|cpu)")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max optimizer steps")
    parser.add_argument("--dry-run", action="store_true", help="Run smoke pipeline without GPU/PyTorch")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_train_config(args.config, src_lang_override=args.src_lang)
    if args.train_data:
        cfg.train_data = args.train_data
    if args.valid_data:
        cfg.valid_data = args.valid_data
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.device:
        cfg.device = args.device
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps

    summary = run_training(cfg, resume_from=args.resume_from, dry_run=args.dry_run)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
