#!/usr/bin/env python3
"""Download and convert EN/JA/ZH -> VI OPUS-MT models to CTranslate2 INT8 (Zero-PyTorch).

Usage:
    python scripts/setup_models.py                  # All 3 languages: en, ja, zh
    python scripts/setup_models.py --langs en       # English -> Vietnamese only
    python scripts/setup_models.py --langs en ja zh --keep-zips

Output layout (matches configs/serve_local.yaml):
    models/ct2/en-vi-int8/
    models/ct2/ja-vi-int8/
    models/ct2/zh-vi-int8/
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = ROOT / "models" / "ct2"

# Commercial-clean Helsinki-NLP Tatoeba-MT models (Apache-2.0 / CC-BY-4.0)
MODEL_SPECS: dict[str, dict[str, str]] = {
    "en": {
        "name": "Helsinki-NLP Tatoeba-MT eng-vie (OPUS+BT)",
        "url": "https://object.pouta.csc.fi/Tatoeba-MT-models/eng-vie/opus+bt-2021-04-10.zip",
        "fallback_url": "https://object.pouta.csc.fi/Tatoeba-MT-models/eng-vie/opus-2020-09-10.zip",
        "dir_name": "en-vi-int8",
    },
    "ja": {
        "name": "Helsinki-NLP Tatoeba-MT jpn-vie",
        "url": "https://object.pouta.csc.fi/Tatoeba-MT-models/jpn-vie/opus-2021-02-18.zip",
        "fallback_url": "https://object.pouta.csc.fi/Tatoeba-MT-models/jpn-vie/opus-2020-06-17.zip",
        "dir_name": "ja-vi-int8",
    },
    "zh": {
        "name": "Helsinki-NLP Tatoeba-MT zho-vie",
        "url": "https://object.pouta.csc.fi/Tatoeba-MT-models/zho-vie/opus-2020-06-17.zip",
        "fallback_url": "",
        "dir_name": "zh-vi-int8",
    },
}


def _download_with_progress(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(".zip.part")
    print(f"  Downloading: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "trans2vn-setup/0.1"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        last_pct = -1
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if pct != last_pct and (pct % 10 == 0 or pct == 100):
                    print(
                        f"    {pct:3d}% ({downloaded / 1_048_576:.1f} / {total / 1_048_576:.1f} MB)",
                        flush=True,
                    )
                    last_pct = pct
    tmp.replace(dest)


def _find_converter_cmd() -> list[str]:
    exe = shutil.which("ct2-opus-mt-converter")
    if exe:
        return [exe]
    # Fallback to sibling Scripts/ or bin/ of current Python interpreter
    py_dir = Path(sys.executable).resolve().parent
    for cand in ("ct2-opus-mt-converter", "ct2-opus-mt-converter.exe"):
        path = py_dir / cand
        if path.exists():
            return [str(path)]
    return [sys.executable, "-m", "ctranslate2.converters.opus_mt"]


def _detect_source_prefix(extract_dir: Path) -> str:
    """Detect whether a Tatoeba-MT model expects a >>vie<< target tag."""
    readme = extract_dir / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8", errors="ignore")
        if ">>vie<<" in text:
            return ">>vie<< "
    return ""


def setup_language(lang: str, out_root: Path, quantization: str, force: bool, keep_zips: bool) -> bool:
    spec = MODEL_SPECS[lang]
    out_dir = out_root / spec["dir_name"]
    if (out_dir / "model.bin").exists() and not force:
        print(f"[{lang}] Already exists at {out_dir} (use --force to reconvert).")
        return True

    print(f"\n=== [{lang.upper()} -> VI] {spec['name']} ===")
    zip_cache_dir = out_root.parent / "_downloads"
    zip_cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = zip_cache_dir / f"{lang}-vi.zip"

    if not zip_path.exists():
        urls = [u for u in (spec["url"], spec["fallback_url"]) if u]
        downloaded = False
        for url in urls:
            try:
                _download_with_progress(url, zip_path)
                downloaded = True
                break
            except Exception as exc:
                print(f"  [warn] Failed {url}: {exc}")
        if not downloaded:
            print(f"[{lang}] ERROR: Could not download model archive.")
            return False
    else:
        print(f"  Using cached archive: {zip_path}")

    with tempfile.TemporaryDirectory(prefix=f"trans2vn-{lang}-") as tmpdir:
        extract_dir = Path(tmpdir) / "raw"
        extract_dir.mkdir(parents=True, exist_ok=True)
        print("  Extracting archive...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        # Locate decoder.yml (may be at root or inside one nested folder)
        decoder_ymls = list(extract_dir.rglob("decoder.yml"))
        if not decoder_ymls:
            print(f"[{lang}] ERROR: decoder.yml not found in {zip_path}")
            return False
        model_src_dir = decoder_ymls[0].parent

        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = _find_converter_cmd() + [
            "--model_dir",
            str(model_src_dir),
            "--output_dir",
            str(out_dir),
            "--quantization",
            quantization,
            "--force",
        ]
        print(f"  Converting to CTranslate2 ({quantization})...")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[{lang}] ERROR: ct2-opus-mt-converter failed:\n{proc.stderr or proc.stdout}")
            return False

        # Copy SentencePiece tokenizer files required at runtime
        for spm_name in ("source.spm", "target.spm", "spm.model"):
            src_spm = model_src_dir / spm_name
            if src_spm.exists():
                shutil.copy2(src_spm, out_dir / spm_name)

        source_prefix = _detect_source_prefix(model_src_dir)
        meta = {
            "source_model": spec["name"],
            "src_lang": lang,
            "tgt_lang": "vi",
            "quantization": quantization,
            "input_format": "raw",
            "source_prefix": source_prefix,
        }
        (out_dir / "trans2vn_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if not keep_zips and zip_path.exists():
        zip_path.unlink()

    size_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1_048_576
    print(f"[{lang}] Ready at {out_dir} ({size_mb:.1f} MB)")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download & convert EN/JA/ZH -> VI models to CTranslate2 INT8")
    parser.add_argument(
        "--langs",
        nargs="+",
        choices=("en", "ja", "zh"),
        default=["en", "ja", "zh"],
        help="Languages to install (default: en ja zh)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT, help="Target models/ct2 directory")
    parser.add_argument("--quantization", default="int8", choices=("int8", "int8_float32", "float16", "float32"))
    parser.add_argument("--force", action="store_true", help="Re-convert even if model already exists")
    parser.add_argument("--keep-zips", action="store_true", help="Keep downloaded OPUS-MT zip archives")
    args = parser.parse_args(argv)

    try:
        import ctranslate2  # noqa: F401
        import sentencepiece  # noqa: F401
    except ImportError:
        print("ERROR: ctranslate2 / sentencepiece not installed. Run: pip install -e \".[serve]\"", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    for lang in args.langs:
        if setup_language(lang, args.out_dir, args.quantization, args.force, args.keep_zips):
            ok_count += 1

    # Remove empty _downloads directory if cleaned up
    dl_dir = args.out_dir.parent / "_downloads"
    if dl_dir.exists() and not any(dl_dir.iterdir()):
        dl_dir.rmdir()

    print(f"\nCompleted: {ok_count}/{len(args.langs)} models ready in {args.out_dir}")
    return 0 if ok_count == len(args.langs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
