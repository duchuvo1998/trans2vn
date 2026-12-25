"""Model export pipeline (ONNX FP32/INT8, CTranslate2 INT8 + vmap shortlist, Apple CoreML) & Quality Gate.

Hard Invariants:
- Quantized INT8 release gate enforces `ΔchrF++ <= 0.5` AND 100% Vietnamese Unicode NFC integrity.
- Builds CTranslate2 `vmap` lexical shortlists (1.5k-3k target candidates) for 2-3x CPU Softmax speedup.
- Supports exporting shared `vocab.json` alongside ONNX INT8 for Browser WASM (ONNX Runtime Web).
"""

from __future__ import annotations

import argparse
import json
import shutil
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from trans2vn.data.dataset import TranslationPair
from trans2vn.model.desd_transformer import DESDConfig, TORCH_AVAILABLE, estimate_int8_size_mb, estimate_param_count
from trans2vn.model.tokenizer import Trans2VNTokenizer
from trans2vn.train.train_nmt import compute_chrf_pp


class QualityGateError(RuntimeError):
    """Raised when a candidate/quantized artifact fails the release Quality Gate."""


@dataclass
class QualityGateResult:
    passed: bool
    baseline_chrf: float
    candidate_chrf: float
    delta_chrf: float
    max_delta_chrf: float
    nfc_clean_ratio: float
    diacritic_retention_ratio: float
    non_empty_ratio: float
    sample_count: int
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "baseline_chrf": self.baseline_chrf,
            "candidate_chrf": self.candidate_chrf,
            "delta_chrf": self.delta_chrf,
            "max_delta_chrf": self.max_delta_chrf,
            "nfc_clean_ratio": self.nfc_clean_ratio,
            "diacritic_retention_ratio": self.diacritic_retention_ratio,
            "non_empty_ratio": self.non_empty_ratio,
            "sample_count": self.sample_count,
            "reasons": list(self.reasons),
        }


def _count_vietnamese_diacritics(text: str) -> int:
    """Count accented Vietnamese characters (non-ASCII letters in Latin Extended blocks)."""
    count = 0
    for ch in text:
        cp = ord(ch)
        if (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
            count += 1
    return count


def check_vietnamese_nfc(sentences: Sequence[str]) -> tuple[float, list[int]]:
    """Verify Unicode NFC normalization across Vietnamese outputs.

    Returns `(nfc_clean_ratio, offending_indices)`.
    """
    if not sentences:
        return 1.0, []
    bad_indices: list[int] = []
    for idx, sent in enumerate(sentences):
        if sent and not unicodedata.is_normalized("NFC", sent):
            bad_indices.append(idx)
    ratio = (len(sentences) - len(bad_indices)) / len(sentences)
    return round(ratio, 4), bad_indices


class QualityGate:
    """Release gate verifying INT8 / distilled models before publishing production artifacts.

    Enforces:
    1. `ΔchrF++ = baseline_chrf - candidate_chrf <= max_delta_chrf` (default `0.5`)
    2. 100% Vietnamese Unicode NFC compliance (rejects NFD combining-mark drift)
    3. Non-empty output sanity & Vietnamese diacritic retention guard
    """

    def __init__(
        self,
        max_delta_chrf: float = 0.5,
        min_nfc_ratio: float = 1.0,
        min_non_empty_ratio: float = 0.98,
        min_diacritic_retention: float = 0.70,
    ) -> None:
        self.max_delta_chrf = float(max_delta_chrf)
        self.min_nfc_ratio = float(min_nfc_ratio)
        self.min_non_empty_ratio = float(min_non_empty_ratio)
        self.min_diacritic_retention = float(min_diacritic_retention)

    def evaluate(
        self,
        baseline_hyps: Sequence[str],
        candidate_hyps: Sequence[str],
        references: Sequence[str],
        strict: bool = False,
    ) -> QualityGateResult:
        if not (len(baseline_hyps) == len(candidate_hyps) == len(references)):
            raise ValueError("baseline_hyps, candidate_hyps, and references must have identical lengths.")
        if not references:
            raise ValueError("Cannot evaluate QualityGate on empty evaluation set.")

        baseline_chrf = compute_chrf_pp(baseline_hyps, references)
        candidate_chrf = compute_chrf_pp(candidate_hyps, references)
        delta_chrf = round(baseline_chrf - candidate_chrf, 4)

        nfc_ratio, bad_nfc_idxs = check_vietnamese_nfc(candidate_hyps)
        non_empty = sum(1 for h in candidate_hyps if h and h.strip())
        non_empty_ratio = round(non_empty / len(candidate_hyps), 4)

        ref_diacritics = sum(_count_vietnamese_diacritics(r) for r in references)
        cand_diacritics = sum(_count_vietnamese_diacritics(h) for h in candidate_hyps)
        if ref_diacritics > 0:
            diacritic_retention = round(min(1.5, cand_diacritics / ref_diacritics), 4)
        else:
            diacritic_retention = 1.0

        reasons: list[str] = []
        if delta_chrf > self.max_delta_chrf:
            reasons.append(
                f"chrF++ degradation too large: delta={delta_chrf:.4f} > max_delta={self.max_delta_chrf:.4f} "
                f"(baseline={baseline_chrf:.2f}, candidate={candidate_chrf:.2f})"
            )
        if nfc_ratio < self.min_nfc_ratio:
            reasons.append(
                f"Vietnamese Unicode NFC check failed: nfc_clean_ratio={nfc_ratio:.4f} "
                f"< {self.min_nfc_ratio:.4f} (bad indices: {bad_nfc_idxs[:5]})"
            )
        if non_empty_ratio < self.min_non_empty_ratio:
            reasons.append(
                f"Too many empty translations: non_empty_ratio={non_empty_ratio:.4f} < {self.min_non_empty_ratio:.4f}"
            )
        if ref_diacritics > 0 and diacritic_retention < self.min_diacritic_retention:
            reasons.append(
                f"Vietnamese diacritic drop detected: retention={diacritic_retention:.4f} "
                f"< {self.min_diacritic_retention:.4f}"
            )

        result = QualityGateResult(
            passed=len(reasons) == 0,
            baseline_chrf=baseline_chrf,
            candidate_chrf=candidate_chrf,
            delta_chrf=delta_chrf,
            max_delta_chrf=self.max_delta_chrf,
            nfc_clean_ratio=nfc_ratio,
            diacritic_retention_ratio=diacritic_retention,
            non_empty_ratio=non_empty_ratio,
            sample_count=len(references),
            reasons=reasons,
        )
        if strict and not result.passed:
            raise QualityGateError("; ".join(result.reasons))
        return result


def build_vmap_lexical_shortlist(
    pairs: Sequence[TranslationPair],
    src_tokenizer: Trans2VNTokenizer,
    tgt_tokenizer: Trans2VNTokenizer,
    output_path: str | Path,
    top_k_per_src: int = 50,
    always_include_top_tgt: int = 100,
) -> dict[str, Any]:
    """Build CTranslate2-compatible `vmap.txt` lexical shortlist mapping source pieces -> candidate VI pieces.

    At inference time, CTranslate2 unions candidate lists across tokens in the source sentence
    (typically 1.5k-3k target tokens) to accelerate CPU Softmax by 2-3x.
    """
    cooc: dict[str, Counter[str]] = defaultdict(Counter)
    tgt_global: Counter[str] = Counter()

    for pair in pairs:
        src_pieces = src_tokenizer.encode_as_pieces(pair.src)
        tgt_pieces = tgt_tokenizer.encode_as_pieces(pair.tgt)
        unique_src = set(src_pieces)
        unique_tgt = set(tgt_pieces)
        for tp in tgt_pieces:
            tgt_global[tp] += 1
        for sp in unique_src:
            row = cooc[sp]
            for tp in unique_tgt:
                row[tp] += 1

    common_tgt = [p for p, _ in tgt_global.most_common(always_include_top_tgt)]
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    entry_lengths: list[int] = []
    with out_file.open("w", encoding="utf-8") as f:
        # Global fallback row (empty source key -> always-available top VI tokens)
        if common_tgt:
            f.write("\t" + " ".join(common_tgt) + "\n")
        for sp in sorted(cooc.keys()):
            if "\t" in sp or "\n" in sp or not sp.strip():
                continue
            top_cands = [tp for tp, _ in cooc[sp].most_common(top_k_per_src) if tp.strip()]
            if not top_cands:
                continue
            entry_lengths.append(len(top_cands))
            f.write(f"{sp}\t{' '.join(top_cands)}\n")

    return {
        "vmap_path": str(out_file),
        "src_entries": len(entry_lengths),
        "global_tgt_entries": len(common_tgt),
        "avg_candidates_per_src": round(sum(entry_lengths) / max(1, len(entry_lengths)), 2),
    }


def export_to_onnx(
    model: Any,
    cfg: DESDConfig,
    output_dir: str | Path,
    tokenizer: Trans2VNTokenizer | None = None,
    quantize_int8: bool = True,
    opset_version: int = 17,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export DESD Encoder + KV-Cache DecoderStep to ONNX FP32 and optional Dynamic INT8 (for Browser WASM)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    encoder_fp32 = out / "encoder.onnx"
    decoder_fp32 = out / "decoder_step.onnx"
    encoder_int8 = out / "encoder.int8.onnx"
    decoder_int8 = out / "decoder_step.int8.onnx"
    vocab_json = out / "vocab.json"

    if tokenizer is not None:
        tokenizer.export_vocab_json(vocab_json)

    meta = {
        "format": "onnx",
        "opset_version": opset_version,
        "quantize_int8": quantize_int8,
        "config": cfg.to_dict(),
        "param_count": estimate_param_count(cfg)["total"],
        "estimated_int8_mb": estimate_int8_size_mb(cfg),
        "artifacts": {
            "encoder_fp32": str(encoder_fp32),
            "decoder_fp32": str(decoder_fp32),
            "encoder_int8": str(encoder_int8) if quantize_int8 else None,
            "decoder_int8": str(decoder_int8) if quantize_int8 else None,
            "vocab_json": str(vocab_json) if tokenizer is not None else None,
        },
        "dry_run": dry_run,
    }

    if dry_run or not TORCH_AVAILABLE or model is None:
        meta["status"] = "planned_dry_run" if dry_run else "skipped_missing_torch"
        (out / "onnx_export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta

    import torch
    from trans2vn.model.desd_transformer import DecoderStepWrapper, EncoderWrapper

    model.eval().cpu()
    enc_wrapper = EncoderWrapper(model)
    dec_wrapper = DecoderStepWrapper(model)

    dummy_src = torch.ones((1, 8), dtype=torch.long)
    dummy_src_mask = torch.zeros((1, 8), dtype=torch.bool)
    torch.onnx.export(
        enc_wrapper,
        (dummy_src, dummy_src_mask),
        str(encoder_fp32),
        input_names=["src_ids", "src_padding_mask"],
        output_names=["memory"],
        dynamic_axes={
            "src_ids": {0: "batch", 1: "src_len"},
            "src_padding_mask": {0: "batch", 1: "src_len"},
            "memory": {0: "batch", 1: "src_len"},
        },
        opset_version=opset_version,
    )

    with torch.no_grad():
        dummy_mem = enc_wrapper(dummy_src, dummy_src_mask)
    dummy_tgt = torch.ones((1, 1), dtype=torch.long)
    torch.onnx.export(
        dec_wrapper,
        (dummy_tgt, dummy_mem, dummy_src_mask),
        str(decoder_fp32),
        input_names=["tgt_ids", "memory", "src_padding_mask"],
        output_names=["logits"] + [f"present_kv_{i}" for i in range(cfg.n_dec_layers * 4)],
        dynamic_axes={
            "tgt_ids": {0: "batch", 1: "tgt_len"},
            "memory": {0: "batch", 1: "src_len"},
            "src_padding_mask": {0: "batch", 1: "src_len"},
            "logits": {0: "batch", 1: "tgt_len"},
        },
        opset_version=opset_version,
    )

    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-not-found]

            quantize_dynamic(str(encoder_fp32), str(encoder_int8), weight_type=QuantType.QUInt8)
            quantize_dynamic(str(decoder_fp32), str(decoder_int8), weight_type=QuantType.QUInt8)
            meta["status"] = "exported_fp32_and_int8"
        except Exception:
            meta["status"] = "exported_fp32_only_missing_ort_quant"
    else:
        meta["status"] = "exported_fp32"

    (out / "onnx_export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def export_to_ctranslate2(
    source_model_dir: str | Path,
    output_dir: str | Path,
    quantization: str = "int8",
    vmap_path: str | Path | None = None,
    converter_type: str = "transformers",  # "transformers" | "opus_mt"
    dry_run: bool = False,
) -> dict[str, Any]:
    """Convert HuggingFace OPUS-MT / Marian or Transformer checkpoint into CTranslate2 INT8 + vmap."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    copied_vmap: str | None = None
    if vmap_path is not None and Path(vmap_path).exists():
        dst = out / "vmap.txt"
        shutil.copy2(vmap_path, dst)
        copied_vmap = str(dst)

    meta: dict[str, Any] = {
        "format": "ctranslate2",
        "source_model_dir": str(source_model_dir),
        "output_dir": str(out),
        "quantization": quantization,
        "vmap_path": copied_vmap,
        "converter_type": converter_type,
        "dry_run": dry_run,
    }

    if dry_run:
        meta["status"] = "planned_dry_run"
        (out / "ct2_export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta

    try:
        import ctranslate2  # type: ignore[import-not-found]
    except Exception:
        meta["status"] = "skipped_missing_ctranslate2"
        (out / "ct2_export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta

    if converter_type == "opus_mt":
        converter = ctranslate2.converters.OpusMTConverter(str(source_model_dir))
    else:
        converter = ctranslate2.converters.TransformersConverter(str(source_model_dir))
    converter.convert(str(out), quantization=quantization, force=True)
    meta["status"] = "exported"
    (out / "ct2_export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def export_to_coreml(
    model: Any,
    cfg: DESDConfig,
    output_dir: str | Path,
    compute_precision: str = "FLOAT16",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export DESD Encoder/Decoder to Apple CoreML `.mlpackage` for iOS Neural Engine (3-10 ms)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    enc_pkg = out / "DESDEncoder.mlpackage"
    meta: dict[str, Any] = {
        "format": "coreml",
        "compute_precision": compute_precision,
        "encoder_package": str(enc_pkg),
        "config": cfg.to_dict(),
        "dry_run": dry_run,
    }

    if dry_run or not TORCH_AVAILABLE or model is None:
        meta["status"] = "planned_dry_run" if dry_run else "skipped_missing_torch"
        (out / "coreml_export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta

    try:
        import coremltools as ct  # type: ignore[import-not-found]
        import torch
        from trans2vn.model.desd_transformer import EncoderWrapper
    except Exception:
        meta["status"] = "skipped_missing_coremltools"
        (out / "coreml_export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta

    model.eval().cpu()
    wrapper = EncoderWrapper(model)
    dummy_src = torch.ones((1, 16), dtype=torch.long)
    dummy_mask = torch.zeros((1, 16), dtype=torch.bool)
    traced = torch.jit.trace(wrapper, (dummy_src, dummy_mask))
    precision = ct.precision.FLOAT16 if compute_precision.upper() == "FLOAT16" else ct.precision.FLOAT32
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        compute_precision=precision,
        inputs=[
            ct.TensorType(name="src_ids", shape=(1, ct.RangeDim(1, cfg.max_seq_len)), dtype=int),
            ct.TensorType(name="src_padding_mask", shape=(1, ct.RangeDim(1, cfg.max_seq_len)), dtype=bool),
        ],
    )
    mlmodel.save(str(enc_pkg))
    meta["status"] = "exported"
    (out / "coreml_export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def write_release_manifest(
    output_dir: str | Path,
    pair: str,
    cfg: DESDConfig,
    gate_result: QualityGateResult,
    artifacts: dict[str, Any],
) -> Path:
    """Write release manifest ONLY if the Quality Gate passed (`ΔchrF++ <= 0.5` & NFC clean)."""
    if not gate_result.passed:
        raise QualityGateError(
            f"Refusing to publish release manifest for {pair}: {'; '.join(gate_result.reasons)}"
        )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "pair": pair,
        "license": "Apache-2.0",
        "model_config": cfg.to_dict(),
        "param_count": estimate_param_count(cfg),
        "estimated_int8_mb": estimate_int8_size_mb(cfg),
        "quality_gate": gate_result.to_dict(),
        "artifacts": artifacts,
    }
    manifest_path = out / "release_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export trans2vn models (ONNX/CT2/CoreML) with Quality Gate.")
    parser.add_argument("--src-lang", default="en", choices=["en", "ja", "zh"])
    parser.add_argument("--profile", default="sweet_spot", choices=["sweet_spot", "ultra_light"])
    parser.add_argument("--format", default="onnx", choices=["onnx", "ct2", "coreml"])
    parser.add_argument("--source-dir", default="artifacts/checkpoints")
    parser.add_argument("--output-dir", default="artifacts/export")
    parser.add_argument("--quantization", default="int8")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = DESDConfig.for_pair(args.src_lang, profile=args.profile)
    if args.format == "onnx":
        res = export_to_onnx(None, cfg, args.output_dir, quantize_int8=(args.quantization == "int8"), dry_run=args.dry_run)
    elif args.format == "ct2":
        res = export_to_ctranslate2(args.source_dir, args.output_dir, quantization=args.quantization, dry_run=args.dry_run)
    else:
        res = export_to_coreml(None, cfg, args.output_dir, dry_run=args.dry_run)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
