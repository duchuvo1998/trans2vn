"""Offline Document-Level Sequence-Level Knowledge Distillation (Seq-KD) Teacher Runner.

Hard Invariant (AGENTS.md #2 — Commercial Clean Apache-2.0 / MIT Only):
- Strictly allows Apache-2.0 teachers:
    * Qwen/Qwen2.5-7B-Instruct
    * Qwen/Qwen2.5-1.5B-Instruct
    * google/madlad400-3b-mt
    * Helsinki-NLP/opus-mt-en-vi / ja-vi / zh-vi
- Immediately REJECTS CC-BY-NC / non-commercial models (NLLB-200, SeamlessM4T, etc.).
- Builds Document-Level prompts translating 10-20 consecutive dialogue lines into natural
  spoken Vietnamese while locking `<reg:...>` pronouns and glossary terms.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from trans2vn.data.lang_detect import detect_lang
from trans2vn.data.normalize import normalize_source, normalize_target
from trans2vn.data.pronoun_tagger import DOMAINS, REGISTERS, detect_vietnamese_register


class LicenseViolationError(ValueError):
    """Raised when a non-commercial (e.g. CC-BY-NC) or unapproved Teacher model is requested."""


@dataclass(frozen=True)
class TeacherSpec:
    model_id: str
    license: str
    kind: str  # "llm" | "seq2seq"
    supported_langs: tuple[str, ...]
    notes: str = ""


ALLOWED_TEACHERS: dict[str, TeacherSpec] = {
    "Qwen/Qwen2.5-7B-Instruct": TeacherSpec(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        license="Apache-2.0",
        kind="llm",
        supported_langs=("en", "ja", "zh"),
        notes="Document-level spoken Vietnamese dialogue teacher (Kaggle/Colab Free T4 16GB).",
    ),
    "Qwen/Qwen2.5-1.5B-Instruct": TeacherSpec(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        license="Apache-2.0",
        kind="llm",
        supported_langs=("en", "ja", "zh"),
        notes="Lightweight Apache-2.0 teacher & optional VOD Pass-2 refiner.",
    ),
    "google/madlad400-3b-mt": TeacherSpec(
        model_id="google/madlad400-3b-mt",
        license="Apache-2.0",
        kind="seq2seq",
        supported_langs=("en", "ja", "zh"),
        notes="Multilingual Apache-2.0 MT teacher for large-scale parallel distillation.",
    ),
    "Helsinki-NLP/opus-mt-en-vi": TeacherSpec(
        model_id="Helsinki-NLP/opus-mt-en-vi",
        license="Apache-2.0",
        kind="seq2seq",
        supported_langs=("en",),
        notes="Fast Apache-2.0 EN->VI MarianMT baseline & teacher.",
    ),
    "Helsinki-NLP/opus-mt-ja-vi": TeacherSpec(
        model_id="Helsinki-NLP/opus-mt-ja-vi",
        license="Apache-2.0",
        kind="seq2seq",
        supported_langs=("ja",),
        notes="Fast Apache-2.0 JA->VI MarianMT baseline & teacher.",
    ),
    "Helsinki-NLP/opus-mt-zh-vi": TeacherSpec(
        model_id="Helsinki-NLP/opus-mt-zh-vi",
        license="Apache-2.0",
        kind="seq2seq",
        supported_langs=("zh",),
        notes="Fast Apache-2.0 ZH->VI MarianMT baseline & teacher.",
    ),
}

# Patterns strictly forbidden due to CC-BY-NC or restrictive non-commercial licenses
FORBIDDEN_MODEL_PATTERNS: tuple[str, ...] = (
    "nllb",
    "seamless",
    "m4t",
    "seamlessm4t",
    "facebook/nllb",
    "facebook/seamless",
    "cc-by-nc",
    "meta-llama",
)

REGISTER_GUIDANCE: dict[str, str] = {
    "minh-ban": "Use first-person 'mình' and address viewers as 'các bạn / mọi người', with friendly vlog/YouTube particles ('nhé', 'nha', 'nè').",
    "toi-ban": "Use polite 'tôi / chúng tôi' and address listeners as 'anh/chị / các bạn' with respectful 'ạ' for news, business, or technical topics.",
    "anh-em": "Use familiar senior-to-junior 'anh' -> 'em' phrasing natural for dramas and everyday dialogue ('nhé', 'đấy', 'đi').",
    "em-anh": "Use familiar junior-to-senior 'em' -> 'anh' phrasing with warm politeness ('ạ', 'nhé', 'đấy').",
    "tao-may": "Use rough casual friend/gamer register 'tao' -> 'mày' suitable for gaming, reactions, and banter.",
    "to-cau": "Use gentle peer/school register 'tớ' -> 'cậu' suitable for slice-of-life and school anime.",
    "ta-nguoi": "Use archaic historical/wuxia register 'ta / tại hạ / bổn tọa' -> 'ngươi / đạo hữu / các hạ'.",
    "auto": "Infer the most natural Vietnamese pronoun pair from dialogue context and keep it consistent across the entire block.",
}

_RE_NUMBERED_LINE = re.compile(r"^\s*(?:\[(\d+)\]|(\d+)[.):-])\s*(.+?)\s*$")


def validate_teacher_model(model_id: str) -> TeacherSpec:
    """Validate that `model_id` is Apache-2.0 commercial-clean and NOT CC-BY-NC."""
    cleaned = model_id.strip()
    lower = cleaned.lower()
    for bad in FORBIDDEN_MODEL_PATTERNS:
        if bad in lower:
            raise LicenseViolationError(
                f"Teacher model {model_id!r} is REJECTED (matches non-commercial / CC-BY-NC pattern {bad!r}). "
                f"Use Apache-2.0 teachers only: {', '.join(ALLOWED_TEACHERS)}."
            )

    # Exact or case-insensitive lookup in allowlist
    for canonical, spec in ALLOWED_TEACHERS.items():
        if canonical.lower() == lower:
            return spec

    raise LicenseViolationError(
        f"Teacher model {model_id!r} is not in the approved Apache-2.0 teacher registry. "
        f"Approved models: {', '.join(ALLOWED_TEACHERS)}."
    )


def chunk_dialogue_turns(
    turns: Sequence[dict[str, Any]],
    min_turns: int = 10,
    max_turns: int = 20,
) -> list[list[dict[str, Any]]]:
    """Group consecutive subtitle turns into document-level chunks of 10-20 lines."""
    if not turns:
        return []
    max_turns = max(1, max_turns)
    min_turns = max(1, min(min_turns, max_turns))

    chunks: list[list[dict[str, Any]]] = []
    i = 0
    n = len(turns)
    while i < n:
        rem = n - i
        if rem <= max_turns:
            chunks.append(list(turns[i:]))
            break
        if rem < max_turns + min_turns:
            split_at = rem // 2
            chunks.append(list(turns[i : i + split_at]))
            i += split_at
        else:
            chunks.append(list(turns[i : i + max_turns]))
            i += max_turns
    return chunks


def build_dialogue_distill_prompt(
    turns: Sequence[dict[str, Any]],
    src_lang: str = "en",
    domain: str = "general",
    register: str = "auto",
    glossary: Sequence[tuple[str, str]] | None = None,
) -> dict[str, str]:
    """Build system & user prompt for Document-Level Seq-KD over a 10-20 turn dialogue block."""
    dom = domain if domain in DOMAINS else "general"
    reg = register if register in REGISTERS else "auto"
    lang_label = {"en": "English", "ja": "Japanese", "zh": "Chinese"}.get(src_lang, src_lang)

    glossary_block = ""
    if glossary:
        pairs_str = ", ".join(f"{s} -> {t}" for s, t in glossary if s and t)
        if pairs_str:
            glossary_block = f"\n- Strictly preserve this terminology/proper-noun glossary: {pairs_str}."

    system_prompt = (
        "You are a professional video subtitle translator for the trans2vn system.\n"
        f"Task: Translate the entire {lang_label} dialogue block into natural spoken Vietnamese, "
        "preserving idioms and character tone — NEVER translate stiffly word-by-word.\n"
        f"- Domain: <dom:{dom}>\n"
        f"- Locked pronoun register: <reg:{reg}> — {REGISTER_GUIDANCE[reg]}\n"
        "- Watch speaker tags [A]/[B]: flip pronoun direction accordingly whenever the speaker changes."
        f"{glossary_block}\n"
        "- Return the EXACT number of lines formatted as `[1] <Unicode NFC Vietnamese translation>` with no extra commentary."
    )

    lines: list[str] = []
    for idx, turn in enumerate(turns, start=1):
        raw_src = str(turn.get("src", ""))
        norm_src = normalize_source(raw_src, lang=src_lang)
        spk = str(turn.get("spk") or turn.get("speaker") or "N")
        spk_prefix = f"[{spk}] " if spk in ("A", "B") else ""
        lines.append(f"[{idx}] {spk_prefix}{norm_src}")

    user_prompt = (
        f"Translate the following dialogue block ({len(turns)} lines) into Unicode NFC Vietnamese:\n"
        + "\n".join(lines)
    )
    return {
        "system": system_prompt,
        "user": user_prompt,
        "domain": dom,
        "register": reg,
        "src_lang": src_lang,
    }


def parse_teacher_dialogue_output(raw_output: str, expected_count: int) -> list[str]:
    """Parse numbered `[1] ...` teacher output into aligned NFC Vietnamese lines."""
    indexed: dict[int, str] = {}
    fallback_lines: list[str] = []
    for line in raw_output.splitlines():
        s = line.strip()
        if not s:
            continue
        m = _RE_NUMBERED_LINE.match(s)
        if m:
            idx = int(m.group(1) or m.group(2))
            indexed[idx] = normalize_target(m.group(3))
        else:
            fallback_lines.append(normalize_target(s))

    results: list[str] = []
    for i in range(1, expected_count + 1):
        if i in indexed:
            results.append(indexed[i])
        elif i - 1 < len(fallback_lines):
            results.append(fallback_lines[i - 1])
        else:
            results.append("")
    return results


def _build_hf_teacher_fn(spec: TeacherSpec) -> Callable[[dict[str, str], list[dict[str, Any]]], list[str]]:
    """Lazy-load HuggingFace `transformers` Apache-2.0 teacher (intended for Kaggle/Colab Free T4)."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
    except Exception as exc:  # pragma: no cover - optional heavy teacher stack
        raise RuntimeError(
            "Running real teacher inference requires `pip install -e '.[train,teacher]'` (torch + transformers)."
        ) from exc

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

    if spec.kind == "llm":
        tok = AutoTokenizer.from_pretrained(spec.model_id)
        model = AutoModelForCausalLM.from_pretrained(spec.model_id, torch_dtype=dtype).to(device)
        model.eval()

        def _run_llm(prompt: dict[str, str], chunk: list[dict[str, Any]]) -> list[str]:
            messages = [
                {"role": "system", "content": prompt["system"]},
                {"role": "user", "content": prompt["user"]},
            ]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=max(128, len(chunk) * 48), do_sample=False)
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            decoded = tok.decode(gen_ids, skip_special_tokens=True)
            return parse_teacher_dialogue_output(decoded, len(chunk))

        return _run_llm

    tok = AutoTokenizer.from_pretrained(spec.model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(spec.model_id, torch_dtype=dtype).to(device)
    model.eval()

    def _run_seq2seq(prompt: dict[str, str], chunk: list[dict[str, Any]]) -> list[str]:
        is_madlad = "madlad" in spec.model_id.lower()
        src_texts = [
            ("<2vi> " if is_madlad else "") + normalize_source(str(t["src"]), lang=prompt["src_lang"])
            for t in chunk
        ]
        inputs = tok(src_texts, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=128, num_beams=2)
        decoded = tok.batch_decode(out, skip_special_tokens=True)
        return [normalize_target(x) for x in decoded]

    return _run_seq2seq


def run_distillation(
    input_path: str | Path,
    output_path: str | Path,
    teacher_model: str = "Qwen/Qwen2.5-7B-Instruct",
    src_lang: str = "auto",
    domain: str = "general",
    register: str = "auto",
    min_turns: int = 10,
    max_turns: int = 20,
    glossary: Sequence[tuple[str, str]] | None = None,
    teacher_fn: Callable[[dict[str, str], list[dict[str, Any]]], list[str]] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run offline Document-Level Seq-KD using an approved Apache-2.0 teacher model."""
    spec = validate_teacher_model(teacher_model)

    in_file = Path(input_path)
    turns: list[dict[str, Any]] = []
    with in_file.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if in_file.suffix.lower() == ".jsonl":
                turns.append(json.loads(s))
            else:
                turns.append({"src": s})

    if not turns:
        raise ValueError(f"No input turns found in {input_path}")

    resolved_lang = src_lang.lower()
    if resolved_lang == "auto":
        resolved_lang = detect_lang(str(turns[0].get("src", "")))
    elif resolved_lang.startswith("zh"):
        resolved_lang = "zh"

    if resolved_lang not in spec.supported_langs:
        raise ValueError(
            f"Teacher {spec.model_id} supports {spec.supported_langs}, not src_lang={resolved_lang!r}."
        )

    chunks = chunk_dialogue_turns(turns, min_turns=min_turns, max_turns=max_turns)

    if teacher_fn is None:
        if dry_run:
            teacher_fn = lambda prompt, chunk: [
                normalize_target(str(t.get("tgt") or f"[dry-run:{prompt['register']}] {t.get('src', '')}"))
                for t in chunk
            ]
        else:
            teacher_fn = _build_hf_teacher_fn(spec)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_file.open("w", encoding="utf-8") as out_f:
        for chunk in chunks:
            chunk_dom = str(chunk[0].get("dom") or chunk[0].get("domain") or domain)
            chunk_reg = str(chunk[0].get("reg") or chunk[0].get("register") or register)
            prompt = build_dialogue_distill_prompt(
                chunk,
                src_lang=resolved_lang,
                domain=chunk_dom,
                register=chunk_reg,
                glossary=glossary,
            )
            translations = teacher_fn(prompt, chunk)
            prev_srcs: list[str] = []
            for idx, (turn, vi_tgt) in enumerate(zip(chunk, translations)):
                norm_src = normalize_source(str(turn.get("src", "")), lang=resolved_lang)
                norm_tgt = normalize_target(vi_tgt)
                if not norm_src or not norm_tgt:
                    continue
                next_src = (
                    normalize_source(str(chunk[idx + 1].get("src", "")), lang=resolved_lang)
                    if idx + 1 < len(chunk)
                    else None
                )
                detected_reg = chunk_reg if chunk_reg != "auto" else (detect_vietnamese_register(norm_tgt) or "auto")
                record: dict[str, Any] = {
                    "src_lang": resolved_lang,
                    "dom": chunk_dom,
                    "reg": detected_reg,
                    "spk": str(turn.get("spk") or turn.get("speaker") or "N"),
                    "src": norm_src,
                    "tgt": norm_tgt,
                    "teacher": spec.model_id,
                    "license": spec.license,
                }
                if prev_srcs:
                    record["prev"] = prev_srcs[-3:]
                if next_src:
                    record["next"] = next_src
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
                prev_srcs.append(norm_src)

    return {
        "teacher": spec.model_id,
        "license": spec.license,
        "src_lang": resolved_lang,
        "chunks": len(chunks),
        "written_pairs": written,
        "output_path": str(out_file),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline Document-Level Seq-KD using Apache-2.0 teachers only.")
    parser.add_argument("--input", required=True, help="Input JSONL or raw text file")
    parser.add_argument("--output", required=True, help="Output distilled JSONL file")
    parser.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct", help="Apache-2.0 teacher model ID")
    parser.add_argument("--src-lang", default="auto", choices=["auto", "en", "ja", "zh"])
    parser.add_argument("--domain", default="general", choices=list(DOMAINS))
    parser.add_argument("--register", default="auto", choices=list(REGISTERS))
    parser.add_argument("--min-turns", type=int, default=10)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_distillation(
        input_path=args.input,
        output_path=args.output,
        teacher_model=args.teacher,
        src_lang=args.src_lang,
        domain=args.domain,
        register=args.register,
        min_turns=args.min_turns,
        max_turns=args.max_turns,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
