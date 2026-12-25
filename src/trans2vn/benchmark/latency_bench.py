"""Latency & Memory Benchmark Harness for trans2vn (EN / JA / ZH -> VI).

Measures:
- P50 / P95 / P99 / mean latency (ms) across subtitle chunk lengths 3 / 6 / 12 / 20 words/units
- Process RAM RSS (MB) via `/proc/self/status` (VmRSS) or `resource.getrusage` fallback
- Outputs structured JSON + GitHub-Flavored Markdown tables for CI and roadmap tracking
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from trans2vn.data.normalize import normalize_source, normalize_target
from trans2vn.data.pronoun_tagger import pack_context_window
from trans2vn.model.tokenizer import SimpleSubwordTokenizer, TokenizerConfig

# Built-in realistic subtitle chunks at 3 / 6 / 12 / 20 word/unit buckets for EN / JA / ZH
BENCHMARK_CORPUS: dict[str, dict[int, str]] = {
    "en": {
        3: "Wait right here.",
        6: "Welcome back to the channel everyone!",
        12: "Today we are deploying our real time subtitle server on a VPS.",
        20: "If the audio stream pauses for a moment do not worry because our client keeps the WebSocket connection alive automatically.",
    },
    "ja": {
        3: "待ってくれ！",
        6: "最後まで見てくれてありがとう！",
        12: "今日は無料で使えるサーバーに字幕翻訳システムを構築してみます。",
        20: "音声データが途切れてもクライアント側で自動的に再接続するのでライブ配信中でも途切れずに日本語字幕を翻訳できます。",
    },
    "zh": {
        3: "等一下！",
        6: "我們來測試一下翻譯速度吧。",
        12: "今天我們要展示如何在免費伺服器上部署超低延遲即時字幕系統。",
        20: "即使網路暫時出現波動客戶端也會自動切換到備用節點或瀏覽器內建模型確保雙語字幕流暢不中斷地顯示。",
    },
}


def measure_rss_mb() -> float:
    """Measure current process Resident Set Size (RAM RSS) in MiB."""
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        try:
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = float(parts[1])
                        return round(kb / 1024.0, 2)
        except Exception:
            pass

    usage = resource.getrusage(resource.RUSAGE_SELF)
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    if sys.platform == "darwin":
        return round(float(usage.ru_maxrss) / (1024.0 * 1024.0), 2)
    return round(float(usage.ru_maxrss) / 1024.0, 2)


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolated percentile `p` (0..100) of a non-empty numeric sequence."""
    if not values:
        return 0.0
    if not (0.0 <= p <= 100.0):
        raise ValueError(f"Percentile must be in [0, 100], got {p}")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(ordered[lo], 4)
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 4)


@dataclass
class BenchmarkBucket:
    src_lang: str
    chunk_length: int
    iterations: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    throughput_sps: float


@dataclass
class BenchmarkReport:
    engine_name: str
    platform_info: str
    python_version: str
    rss_mb_before: float
    rss_mb_after: float
    rss_mb_delta: float
    buckets: list[BenchmarkBucket]

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_name": self.engine_name,
            "platform_info": self.platform_info,
            "python_version": self.python_version,
            "rss_mb_before": self.rss_mb_before,
            "rss_mb_after": self.rss_mb_after,
            "rss_mb_delta": self.rss_mb_delta,
            "buckets": [asdict(b) for b in self.buckets],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out

    def to_markdown(self) -> str:
        lines = [
            f"### Latency Benchmark — `{self.engine_name}`",
            "",
            f"- **Platform:** `{self.platform_info}` | **Python:** `{self.python_version}`",
            f"- **RAM RSS:** before `{self.rss_mb_before:.2f} MB` → after `{self.rss_mb_after:.2f} MB` "
            f"(Δ `{self.rss_mb_delta:+.2f} MB`)",
            "",
            "| Pair | Chunk Len | Iters | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | Throughput (sent/s) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for b in self.buckets:
            lines.append(
                f"| `{b.src_lang}→vi` | {b.chunk_length} | {b.iterations} | "
                f"{b.p50_ms:.3f} | {b.p95_ms:.3f} | {b.p99_ms:.3f} | "
                f"{b.mean_ms:.3f} | {b.throughput_sps:.1f} |"
            )
        return "\n".join(lines)


def _build_default_smoke_translator() -> Callable[[str, str], str]:
    """Zero-dependency local smoke pipeline exercising normalization + context packing + tokenizer."""
    seed_texts = [text for lang_map in BENCHMARK_CORPUS.values() for text in lang_map.values()]
    tok = SimpleSubwordTokenizer(config=TokenizerConfig(vocab_size=2000)).train(seed_texts)

    def _smoke_translate(text: str, src_lang: str) -> str:
        norm = normalize_source(text, lang=src_lang)
        packed = pack_context_window(cur_text=norm, domain="tech", register="minh-ban")
        ids = tok.encode(packed, add_eos=True)
        out = tok.decode(ids, skip_special_tokens=True)
        return normalize_target(out)

    return _smoke_translate


def run_latency_benchmark(
    translate_fn: Callable[[str, str], str] | None = None,
    pairs: Sequence[str] = ("en", "ja", "zh"),
    chunk_lengths: Sequence[int] = (3, 6, 12, 20),
    warmup: int = 5,
    iterations: int = 30,
    engine_name: str = "smoke_pipeline",
) -> BenchmarkReport:
    """Execute P50/P95/P99 latency & RSS benchmark across pairs and chunk lengths."""
    fn = translate_fn or _build_default_smoke_translator()
    rss_before = measure_rss_mb()
    buckets: list[BenchmarkBucket] = []

    for lang in pairs:
        lang_key = lang.lower()
        if lang_key not in BENCHMARK_CORPUS:
            raise ValueError(f"Unsupported benchmark language: {lang!r}")
        for clen in chunk_lengths:
            sample_text = BENCHMARK_CORPUS[lang_key].get(int(clen))
            if sample_text is None:
                # Synthesize closest length if custom chunk_length requested
                base = BENCHMARK_CORPUS[lang_key][12]
                sample_text = base[: max(3, int(clen) * 4)]

            for _ in range(max(0, warmup)):
                fn(sample_text, lang_key)

            latencies_ms: list[float] = []
            for _ in range(max(1, iterations)):
                t0 = time.perf_counter_ns()
                fn(sample_text, lang_key)
                elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                latencies_ms.append(elapsed_ms)

            mean_ms = sum(latencies_ms) / len(latencies_ms)
            throughput = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
            buckets.append(
                BenchmarkBucket(
                    src_lang=lang_key,
                    chunk_length=int(clen),
                    iterations=len(latencies_ms),
                    p50_ms=percentile(latencies_ms, 50.0),
                    p95_ms=percentile(latencies_ms, 95.0),
                    p99_ms=percentile(latencies_ms, 99.0),
                    mean_ms=round(mean_ms, 4),
                    min_ms=round(min(latencies_ms), 4),
                    max_ms=round(max(latencies_ms), 4),
                    throughput_sps=round(throughput, 1),
                )
            )

    rss_after = measure_rss_mb()
    return BenchmarkReport(
        engine_name=engine_name,
        platform_info=f"{platform.system()} {platform.machine()} ({os.cpu_count() or 1} cores)",
        python_version=platform.python_version(),
        rss_mb_before=rss_before,
        rss_mb_after=rss_after,
        rss_mb_delta=round(rss_after - rss_before, 2),
        buckets=buckets,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark trans2vn P50/P95/P99 latency & RAM RSS.")
    parser.add_argument("--pairs", nargs="+", default=["en", "ja", "zh"], choices=["en", "ja", "zh"])
    parser.add_argument("--chunk-lengths", nargs="+", type=int, default=[3, 6, 12, 20])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--engine-name", default="smoke_pipeline")
    parser.add_argument("--output-json", default=None, help="Optional path to save JSON report")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown table instead of JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_latency_benchmark(
        pairs=args.pairs,
        chunk_lengths=args.chunk_lengths,
        warmup=args.warmup,
        iterations=args.iterations,
        engine_name=args.engine_name,
    )
    if args.output_json:
        report.save_json(args.output_json)
    if args.markdown:
        print(report.to_markdown())
    else:
        print(report.to_json())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
