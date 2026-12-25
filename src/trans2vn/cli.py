"""Unified CLI for trans2vn: `python -m trans2vn.cli {train,distill,export,bench,serve,translate}`.

Hard Invariant (AGENTS.md #1 — Zero PyTorch at Runtime Production):
- Top-level module imports ONLY Python stdlib.
- Every subcommand lazily imports ONLY its own target module so `serve` and `translate`
  NEVER pull in `torch`, `transformers`, or `fastapi`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from typing import Sequence


def _cmd_train(argv: Sequence[str]) -> int:
    mod = importlib.import_module("trans2vn.train.train_nmt")
    return int(mod.main(argv))


def _cmd_distill(argv: Sequence[str]) -> int:
    mod = importlib.import_module("trans2vn.train.distill_teacher")
    return int(mod.main(argv))


def _cmd_export(argv: Sequence[str]) -> int:
    mod = importlib.import_module("trans2vn.export.export_models")
    return int(mod.main(argv))


def _cmd_bench(argv: Sequence[str]) -> int:
    mod = importlib.import_module("trans2vn.benchmark.latency_bench")
    return int(mod.main(argv))


def _cmd_serve(argv: Sequence[str]) -> int:
    """Launch Zero-PyTorch WebSocket production server (never imports torch/transformers/fastapi)."""
    candidates = ("trans2vn.serve.ws_server", "trans2vn.serve.server", "trans2vn.serve")
    for mod_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        if hasattr(mod, "main"):
            return int(mod.main(list(argv)))

    parser = argparse.ArgumentParser(prog="trans2vn serve", description="Zero-PyTorch WebSocket server")
    parser.add_argument("--config", default="configs/serve_oracle_a1.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            {
                "status": "serve_module_unavailable",
                "hint": "Install serving dependencies (`pip install -e '.[serve]'`) and ensure trans2vn.serve is present.",
                "host": args.host,
                "port": args.port,
                "config": args.config,
            },
            ensure_ascii=False,
        )
    )
    return 1


def _cmd_translate(argv: Sequence[str]) -> int:
    """Zero-PyTorch single-line / batch CLI translation helper."""
    parser = argparse.ArgumentParser(prog="trans2vn translate", description="Translate text to Vietnamese (Zero-PyTorch)")
    parser.add_argument("text", nargs="?", default=None, help="Input subtitle text (reads stdin if omitted)")
    parser.add_argument("--src-lang", default="auto", choices=["auto", "en", "ja", "zh"])
    parser.add_argument("--domain", default="general")
    parser.add_argument("--register", default="auto")
    args = parser.parse_args(argv)

    raw_text = args.text if args.text is not None else sys.stdin.read().strip()
    if not raw_text:
        return 0

    data_mod = importlib.import_module("trans2vn.data")
    lang = data_mod.detect_lang(raw_text) if args.src_lang == "auto" else args.src_lang
    norm_src = data_mod.normalize_source(raw_text, lang=lang)

    # Try Zero-PyTorch inference engine if available
    for mod_name in ("trans2vn.inference.nmt_engine", "trans2vn.inference"):
        try:
            inf_mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        if hasattr(inf_mod, "translate_text"):
            out = inf_mod.translate_text(norm_src, src_lang=lang, domain=args.domain, register=args.register)
            print(out)
            return 0
        if hasattr(inf_mod, "NMTEngine"):
            engine = inf_mod.NMTEngine()
            if hasattr(engine, "translate"):
                out = engine.translate(norm_src, src_lang=lang)
                print(out)
                return 0

    # Minimal Zero-PyTorch fallback showing canonical normalized + context-packed input
    packed = data_mod.pack_context_window(norm_src, domain=args.domain, register=args.register)
    print(json.dumps({"src_lang": lang, "normalized_src": norm_src, "packed_input": packed}, ensure_ascii=False))
    return 0


_SUBCOMMANDS = {
    "train": ("Custom train / incremental fine-tune Pure NMT model", _cmd_train),
    "distill": ("Offline Document-Level Seq-KD (Apache-2.0 teachers only)", _cmd_distill),
    "export": ("Export ONNX / CTranslate2 INT8 + vmap / CoreML with Quality Gate", _cmd_export),
    "bench": ("Run P50/P95/P99 latency & RAM RSS benchmark", _cmd_bench),
    "serve": ("Start Zero-PyTorch WebSocket server (Fast/Heavy Lane)", _cmd_serve),
    "translate": ("Translate subtitle text via Zero-PyTorch inference path", _cmd_translate),
}


def build_root_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trans2vn",
        description="trans2vn — Ultra-low latency EN/JA/ZH -> VI live video subtitle translation CLI",
    )
    sub = parser.add_subparsers(dest="command")
    for name, (help_text, _) in _SUBCOMMANDS.items():
        sub.add_parser(name, help=help_text, add_help=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args or raw_args[0] in ("-h", "--help"):
        build_root_parser().print_help()
        return 0

    cmd = raw_args[0]
    if cmd not in _SUBCOMMANDS:
        print(f"Unknown subcommand: {cmd!r}. Choose from: {', '.join(_SUBCOMMANDS)}", file=sys.stderr)
        return 2

    _, handler = _SUBCOMMANDS[cmd]
    return handler(raw_args[1:])


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
