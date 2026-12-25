"""Phase 3-4 unit tests: DESD Pure NMT, Tokenizer, PC-Friendly Training, Seq-KD, Export Gate & Benchmark."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

from trans2vn.benchmark.latency_bench import measure_rss_mb, percentile, run_latency_benchmark
from trans2vn.data.dataset import load_pairs
from trans2vn.export.export_models import (
    QualityGate,
    QualityGateError,
    build_vmap_lexical_shortlist,
    export_to_coreml,
    export_to_ctranslate2,
    export_to_onnx,
    write_release_manifest,
)
from trans2vn.model.desd_transformer import (
    DESDConfig,
    DecodingConfig,
    apply_repetition_guard_scores,
    estimate_int8_size_mb,
    estimate_param_count,
)
from trans2vn.model.tokenizer import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SimpleSubwordTokenizer,
    TokenizerConfig,
    UNK_ID,
    build_special_tokens,
    train_tokenizer,
)
from trans2vn.train.distill_teacher import (
    ALLOWED_TEACHERS,
    LicenseViolationError,
    build_dialogue_distill_prompt,
    chunk_dialogue_turns,
    parse_teacher_dialogue_output,
    run_distillation,
    validate_teacher_model,
)
from trans2vn.train.hardware import (
    AtomicCheckpointManager,
    DynamicTokenBatcher,
    NaNGuard,
    OSWakeLock,
    detect_hardware,
)
from trans2vn.train.train_nmt import compute_chrf_pp, load_train_config, run_training

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestDESDModelAndMath(unittest.TestCase):
    def test_sweet_spot_param_budget_and_int8_size(self) -> None:
        en_cfg = DESDConfig.for_pair("en", profile="sweet_spot")
        ja_cfg = DESDConfig.for_pair("ja", profile="sweet_spot")
        zh_cfg = DESDConfig.for_pair("zh", profile="sweet_spot")

        self.assertEqual(en_cfg.tying_mode, "3way")
        self.assertEqual(en_cfg.src_vocab_size, 16000)
        self.assertEqual(en_cfg.tgt_vocab_size, 16000)

        for cjk_cfg in (ja_cfg, zh_cfg):
            self.assertEqual(cjk_cfg.tying_mode, "asym_2way")
            self.assertEqual(cjk_cfg.src_vocab_size, 16000)
            self.assertGreaterEqual(cjk_cfg.tgt_vocab_size, 8000)
            self.assertLessEqual(cjk_cfg.tgt_vocab_size, 12000)

        en_counts = estimate_param_count(en_cfg)
        ja_counts = estimate_param_count(ja_cfg)

        # Target DESD v2 budget: 10M - 19M params and 10 - 20 MB INT8
        self.assertGreaterEqual(en_counts["total"], 10_000_000)
        self.assertLessEqual(en_counts["total"], 19_000_000)
        self.assertGreaterEqual(ja_counts["total"], 10_000_000)
        self.assertLessEqual(ja_counts["total"], 19_000_000)

        # Asymmetric 2-way tying must cut output Softmax weights vs 16k 3-way
        self.assertLess(ja_counts["softmax_weights"], en_counts["softmax_weights"])
        self.assertEqual(ja_counts["lm_head_extra"], 0)
        self.assertEqual(en_counts["lm_head_extra"], 0)

        en_mb = estimate_int8_size_mb(en_cfg)
        ja_mb = estimate_int8_size_mb(ja_cfg)
        self.assertTrue(10.0 <= en_mb <= 20.0, f"EN INT8 size out of range: {en_mb} MB")
        self.assertTrue(10.0 <= ja_mb <= 20.0, f"JA INT8 size out of range: {ja_mb} MB")

    def test_ultra_light_and_config_validation(self) -> None:
        ul_ja = DESDConfig.for_pair("ja", profile="ultra_light")
        self.assertEqual(ul_ja.n_enc_layers, 6)
        self.assertEqual(ul_ja.n_dec_layers, 1)
        counts = estimate_param_count(ul_ja)
        self.assertGreaterEqual(counts["total"], 10_000_000)
        self.assertLessEqual(counts["total"], 15_000_000)

        with self.assertRaises(ValueError):
            DESDConfig(tying_mode="3way", src_vocab_size=16000, tgt_vocab_size=10000)
        with self.assertRaises(ValueError):
            DESDConfig(d_model=320, n_heads=7)

    def test_decoding_length_and_repetition_guard(self) -> None:
        dcfg = DecodingConfig()
        self.assertEqual(dcfg.beam_size, 1)
        self.assertEqual(dcfg.compute_max_decoding_length(10), 35)
        self.assertEqual(dcfg.compute_max_decoding_length(100), 128)

        # Generated [5, 6, 7, 5, 6] -> 3-gram (5, 6, 7) must ban token 7 next!
        logits = [0.5, 1.0, 2.0, 0.1, 0.2, 4.0, 3.0, 9.0, 2.5]
        guarded = apply_repetition_guard_scores(
            logits,
            generated_ids=[5, 6, 7, 5, 6],
            repetition_penalty=1.08,
            no_repeat_ngram_size=3,
        )
        self.assertEqual(guarded[7], float("-inf"))
        self.assertAlmostEqual(guarded[5], 4.0 / 1.08, places=5)
        self.assertEqual(guarded[8], 2.5)


class TestTokenizerAndWasmVocab(unittest.TestCase):
    def test_simple_subword_roundtrip_cjk_vn_and_vocab_json(self) -> None:
        corpus = [
            "Welcome back to the channel everyone! 2026",
            "Chào mừng cả nhà đã quay lại kênh nhé!",
            "最後まで見てくれてありがとう！",
            "我们来测试一下翻译速度吧。",
            "<dom:anime> <reg:anh-em> <spk:A> <prev> Wait <cur> Em đợi ở đây nhé!",
        ]
        cfg = TokenizerConfig(vocab_size=800, byte_fallback=True, split_digits=True)
        tok = SimpleSubwordTokenizer(config=cfg).train(corpus, config=cfg)

        self.assertEqual(tok.pad_id, PAD_ID)
        self.assertEqual(tok.bos_id, BOS_ID)
        self.assertEqual(tok.eos_id, EOS_ID)
        self.assertEqual(tok.unk_id, UNK_ID)

        # Verify all required special tokens exist as atomic IDs
        for st in ("<pad>", "<bos>", "<eos>", "<unk>", "<prev>", "<cur>", "<next>", "<term>", "<spk:A>", "<spk:B>", "<dom:anime>", "<reg:anh-em>"):
            self.assertIn(st, build_special_tokens())
            if st == "<unk>":
                self.assertEqual(tok.piece_to_id(st), tok.unk_id)
            else:
                self.assertNotEqual(tok.piece_to_id(st), tok.unk_id)

        # Round-trip EN / VI (NFC) / JA / ZH + unseen rare Kanji via byte_fallback
        samples = [
            "Welcome back to the channel everyone! 2026",
            "Chào mừng cả nhà đã quay lại kênh nhé!",
            "最後まで見てくれてありがとう！",
            "我们来测试一下翻译速度吧。",
            "鬱と薔薇 và tiếng Việt đầy đủ dấu 12345",
        ]
        for text in samples:
            ids = tok.encode(text, add_bos=True, add_eos=True)
            self.assertNotIn(tok.unk_id, ids, f"Byte fallback should avoid <unk> for: {text}")
            decoded = tok.decode(ids, skip_special_tokens=True)
            self.assertTrue(unicodedata.is_normalized("NFC", decoded))
            self.assertEqual(decoded, unicodedata.normalize("NFKC", text))

        # Check split_digits splits multi-digit numbers into single digits
        digit_pieces = tok.encode_as_pieces("2026")
        self.assertTrue(all(sum(c.isdigit() for c in p) <= 1 for p in digit_pieces), digit_pieces)

        # Control tokens preserved cleanly
        tagged = "<dom:anime> <reg:anh-em> <spk:A> <cur> Em đợi ở đây nhé!"
        pieces = tok.encode_as_pieces(tagged)
        self.assertIn("<dom:anime>", pieces)
        self.assertIn("<reg:anh-em>", pieces)
        self.assertIn("<spk:A>", pieces)
        self.assertIn("<cur>", pieces)
        self.assertEqual(tok.decode(tok.encode(tagged), skip_special_tokens=True), "Em đợi ở đây nhé!")

        # Export & reload Browser WASM vocab.json
        with tempfile.TemporaryDirectory() as tmp:
            vpath = Path(tmp) / "vocab.json"
            tok.export_vocab_json(vpath)
            raw = json.loads(vpath.read_text(encoding="utf-8"))
            self.assertEqual(raw["vocab_size"], tok.vocab_size)
            self.assertTrue(raw["byte_fallback"])
            self.assertIn("<reg:minh-ban>", raw["special_tokens"])

            reloaded = SimpleSubwordTokenizer.load(vpath)
            self.assertEqual(reloaded.encode("Chào mừng 2026!"), tok.encode("Chào mừng 2026!"))

            # Unified train_tokenizer exports .vocab.json cleanly even without sentencepiece
            unified = train_tokenizer(corpus, Path(tmp) / "spm_test", config=cfg, prefer_sentencepiece=False)
            self.assertTrue((Path(tmp) / "spm_test.vocab.json").exists())
            self.assertEqual(
                unified.decode(unified.encode("最後まで見てくれてありがとう！")),
                unicodedata.normalize("NFKC", "最後まで見てくれてありがとう！"),
            )


class TestHardwareBatcherAndCheckpoints(unittest.TestCase):
    def test_hardware_auto_detection_profiles(self) -> None:
        rtx3060 = detect_hardware(
            simulated_spec={"device": "cuda", "compute_capability": (8, 6), "vram_gb": 12.0, "device_name": "RTX 3060"}
        )
        self.assertEqual(rtx3060.precision, "bf16")
        self.assertFalse(rtx3060.use_grad_scaler)

        gtx1660 = detect_hardware(
            simulated_spec={"device": "cuda", "compute_capability": (7, 5), "vram_gb": 6.0, "device_name": "GTX 1660"}
        )
        self.assertEqual(gtx1660.precision, "fp16")
        self.assertTrue(gtx1660.nan_guard)
        self.assertTrue(gtx1660.use_grad_scaler)

        mps = detect_hardware(simulated_spec={"device": "mps", "device_name": "Apple M2"})
        self.assertEqual(mps.precision, "fp16")
        self.assertFalse(mps.allow_bitsandbytes)
        self.assertGreater(mps.periodic_empty_cache_steps, 0)

        cpu = detect_hardware(simulated_spec={"device": "cpu", "device_name": "x86_64"})
        self.assertEqual(cpu.precision, "fp32")
        self.assertFalse(cpu.allow_bitsandbytes)

        # NaNGuard fallback from fp16 -> fp32 after 3 consecutive NaNs
        guard = NaNGuard(initial_precision="fp16", max_consecutive_nans=3)
        self.assertFalse(guard.check_loss(float("nan")))
        self.assertFalse(guard.check_loss(float("inf")))
        self.assertEqual(guard.active_precision, "fp16")
        self.assertFalse(guard.check_loss(float("nan")))
        self.assertEqual(guard.active_precision, "fp32")
        self.assertTrue(guard.fell_back_to_fp32)

        # OSWakeLock must enter/exit cleanly without error in container/headless Linux
        with OSWakeLock(reason="unit test") as wl:
            self.assertIsInstance(wl.backend, str)
        self.assertFalse(wl.active)

    def test_dynamic_token_batcher_never_exceeds_max_tokens(self) -> None:
        rng = random.Random(123)
        items = [(i, rng.randint(4, 90), rng.randint(4, 90)) for i in range(250)]
        # Add an oversize outlier to verify drop_oversize=True keeps invariant strict
        items.append((999, 400, 400))

        max_tokens = 256
        batcher = DynamicTokenBatcher(
            items,
            length_fn=lambda x: (x[1], x[2]),
            max_tokens=max_tokens,
            max_sentences=32,
            shuffle=True,
            drop_oversize=True,
            seed=7,
        )
        batches = batcher.build_batches(epoch=0)
        self.assertGreater(len(batches), 0)

        seen_ids: set[int] = set()
        for batch in batches:
            self.assertLessEqual(len(batch), 32)
            max_src = max(x[1] for x in batch)
            max_tgt = max(x[2] for x in batch)
            padded_tokens = len(batch) * (max_src + max_tgt)
            self.assertLessEqual(padded_tokens, max_tokens)
            for x in batch:
                seen_ids.add(x[0])

        self.assertNotIn(999, seen_ids)
        self.assertEqual(len(seen_ids), 250)

        # Resume mid-epoch from start_batch_idx
        resumed = list(batcher.iter_batches(epoch=0, start_batch_idx=2))
        self.assertEqual(len(resumed), len(batches) - 2)
        self.assertEqual(resumed[0][0], 2)

    def test_atomic_checkpoint_manager_resume_and_last_k(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = AtomicCheckpointManager(tmp, last_k=2, serialization="pickle")

            for step, chrf in [(10, 45.0), (20, 52.5), (30, 51.0), (40, 55.2)]:
                mgr.save(
                    step=step,
                    state={
                        "step": step,
                        "epoch": 1,
                        "dataloader_pos": step // 10,
                        "best_metric": max(45.0, chrf),
                        "model_state": {"w": step},
                    },
                    metric=chrf,
                    is_best=(step in (10, 20, 40)),
                )

            # Only last_k=2 step checkpoints remain, plus best.pkl and latest.json, and NO leftover .tmp files
            step_files = mgr.list_step_checkpoints()
            self.assertEqual([p.name for p in step_files], ["step_00000030.pkl", "step_00000040.pkl"])
            tmp_leftovers = list(Path(tmp).glob("*.tmp.*"))
            self.assertEqual(tmp_leftovers, [])

            latest = mgr.load_latest()
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest["step"], 40)
            self.assertEqual(latest["dataloader_pos"], 4)
            self.assertEqual(latest["model_state"], {"w": 40})

            best = mgr.load_best()
            self.assertIsNotNone(best)
            assert best is not None
            self.assertAlmostEqual(best["metric"], 55.2, places=3)


class TestDistillationAndTrainingPipeline(unittest.TestCase):
    def test_distill_teacher_license_guard_and_dialogue_prompt(self) -> None:
        # Approved Apache-2.0 teachers pass
        for model_id in ALLOWED_TEACHERS:
            spec = validate_teacher_model(model_id)
            self.assertEqual(spec.license, "Apache-2.0")

        # Forbidden CC-BY-NC models rejected immediately
        for forbidden in (
            "facebook/nllb-200-distilled-600M",
            "facebook/nllb-200-3.3B",
            "facebook/seamless-m4t-v2-large",
            "seamlessM4T_large",
            "meta-llama/Meta-Llama-3-8B",
            "some-unknown/model",
        ):
            with self.assertRaises(LicenseViolationError):
                validate_teacher_model(forbidden)

        turns = [{"src": f"Line {i}: What are you doing?", "spk": "A" if i % 2 == 0 else "B"} for i in range(1, 26)]
        chunks = chunk_dialogue_turns(turns, min_turns=10, max_turns=20)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(10 <= len(c) <= 20 for c in chunks))

        prompt = build_dialogue_distill_prompt(
            chunks[0],
            src_lang="en",
            domain="movie",
            register="anh-em",
            glossary=[("Sensei", "Thầy")],
        )
        self.assertIn("<dom:movie>", prompt["system"])
        self.assertIn("<reg:anh-em>", prompt["system"])
        self.assertIn("Sensei -> Thầy", prompt["system"])
        self.assertIn("[1] [B] Line 1:", prompt["user"])

        # Parse numbered output and verify NFC normalization
        raw_out = "[1] Em đang làm gì đấy?\n[2] Anh đang đợi em đây nè.\n"
        parsed = parse_teacher_dialogue_output(raw_out, expected_count=2)
        self.assertEqual(parsed, ["Em đang làm gì đấy?", "Anh đang đợi em đây nè."])
        self.assertTrue(all(unicodedata.is_normalized("NFC", s) for s in parsed))

        # Run full distillation dry-run pipeline
        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "distilled_en.jsonl"
            summary = run_distillation(
                input_path=REPO_ROOT / "data/sample/train.jsonl",
                output_path=out_jsonl,
                teacher_model="Qwen/Qwen2.5-7B-Instruct",
                src_lang="en",
                dry_run=True,
            )
            self.assertEqual(summary["license"], "Apache-2.0")
            self.assertGreater(summary["written_pairs"], 0)
            lines = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), summary["written_pairs"])
            self.assertEqual(lines[0]["teacher"], "Qwen/Qwen2.5-7B-Instruct")

    def test_yaml_configs_and_dry_run_training_with_resume(self) -> None:
        low_vram_cfg = load_train_config(REPO_ROOT / "configs/train_pc_low_vram.yaml", src_lang_override="en")
        self.assertEqual(low_vram_cfg.max_tokens, 2048)
        self.assertEqual(low_vram_cfg.grad_accum, 16)
        self.assertEqual(low_vram_cfg.model.tying_mode, "3way")

        desd_ja_cfg = load_train_config(REPO_ROOT / "configs/train_desd_student.yaml", src_lang_override="ja")
        self.assertEqual(desd_ja_cfg.model.n_enc_layers, 6)
        self.assertEqual(desd_ja_cfg.model.n_dec_layers, 2)
        self.assertEqual(desd_ja_cfg.model.d_model, 320)
        self.assertEqual(desd_ja_cfg.model.d_ff, 1280)
        self.assertEqual(desd_ja_cfg.model.tying_mode, "asym_2way")
        self.assertEqual(desd_ja_cfg.model.src_vocab_size, 16000)
        self.assertEqual(desd_ja_cfg.model.tgt_vocab_size, 10000)

        with tempfile.TemporaryDirectory() as tmp:
            desd_en_cfg = load_train_config(REPO_ROOT / "configs/train_desd_student.yaml", src_lang_override="en")
            desd_en_cfg.train_data = str(REPO_ROOT / "data/sample/train.jsonl")
            desd_en_cfg.valid_data = str(REPO_ROOT / "data/sample/valid.jsonl")
            desd_en_cfg.output_dir = str(Path(tmp) / "run1")
            desd_en_cfg.max_epochs = 2
            desd_en_cfg.max_steps = 5
            desd_en_cfg.save_every_steps = 2

            summary1 = run_training(desd_en_cfg, dry_run=True)
            self.assertGreater(summary1["valid_chrf_pp"], 90.0)
            self.assertTrue(Path(summary1["latest_checkpoint"]).exists())

            # Resume from checkpoint directory
            desd_en_cfg.max_epochs = 3
            desd_en_cfg.max_steps = 8
            summary2 = run_training(desd_en_cfg, resume_from=Path(tmp) / "run1" / "checkpoints", dry_run=True)
            self.assertGreaterEqual(summary2["final_step"], summary1["final_step"])


class TestQualityGateExportAndBenchmark(unittest.TestCase):
    def test_chrf_pp_and_quality_gate_pass_fail(self) -> None:
        refs = [
            "Chào mừng cả nhà đã quay lại kênh nhé!",
            "Em đợi ở đây nhé, anh quay lại ngay.",
            "Hệ thống sẽ nén dữ liệu âm thanh rồi mới gửi đi ạ.",
        ]
        # Identical baseline & candidate -> delta = 0.0 -> PASS
        self.assertAlmostEqual(compute_chrf_pp(refs, refs), 100.0, places=3)

        gate = QualityGate(max_delta_chrf=0.5)
        pass_res = gate.evaluate(refs, refs, refs, strict=True)
        self.assertTrue(pass_res.passed)
        self.assertLessEqual(pass_res.delta_chrf, 0.5)
        self.assertEqual(pass_res.nfc_clean_ratio, 1.0)

        # Degraded candidate -> delta > 0.5 -> FAIL
        degraded = [
            "Chào cả nhà quay lại.",
            "Đợi đây quay lại.",
            "Nén âm thanh gửi đi.",
        ]
        fail_res = gate.evaluate(refs, degraded, refs, strict=False)
        self.assertFalse(fail_res.passed)
        self.assertGreater(fail_res.delta_chrf, 0.5)
        with self.assertRaises(QualityGateError):
            gate.evaluate(refs, degraded, refs, strict=True)

        # NFD decomposed Vietnamese candidate -> NFC check FAILS
        nfd_cands = [unicodedata.normalize("NFD", r) for r in refs]
        nfc_fail = gate.evaluate(refs, nfd_cands, refs, strict=False)
        self.assertFalse(nfc_fail.passed)
        self.assertLess(nfc_fail.nfc_clean_ratio, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = DESDConfig.for_pair("zh", profile="sweet_spot")
            with self.assertRaises(QualityGateError):
                write_release_manifest(tmp, "zh-vi", cfg, fail_res, {})
            mpath = write_release_manifest(tmp, "zh-vi", cfg, pass_res, {"onnx": "encoder.int8.onnx"})
            self.assertTrue(mpath.exists())

    def test_vmap_and_export_helpers_dry_run(self) -> None:
        pairs = load_pairs(REPO_ROOT / "data/sample/train.jsonl", src_lang_filter="en")
        with tempfile.TemporaryDirectory() as tmp:
            tok = train_tokenizer(
                [p.src for p in pairs] + [p.tgt for p in pairs],
                Path(tmp) / "spm_en_vi",
                config=TokenizerConfig(vocab_size=500),
                prefer_sentencepiece=False,
            )
            vmap_info = build_vmap_lexical_shortlist(pairs, tok, tok, Path(tmp) / "vmap.txt", top_k_per_src=20)
            self.assertGreater(vmap_info["src_entries"], 0)
            self.assertTrue(Path(vmap_info["vmap_path"]).exists())

            cfg = DESDConfig.for_pair("en", profile="sweet_spot")
            onnx_meta = export_to_onnx(None, cfg, Path(tmp) / "onnx", tokenizer=tok, dry_run=True)
            self.assertEqual(onnx_meta["status"], "planned_dry_run")
            self.assertTrue((Path(tmp) / "onnx" / "vocab.json").exists())

            ct2_meta = export_to_ctranslate2(Path(tmp), Path(tmp) / "ct2", vmap_path=vmap_info["vmap_path"], dry_run=True)
            self.assertTrue((Path(tmp) / "ct2" / "vmap.txt").exists())

            coreml_meta = export_to_coreml(None, cfg, Path(tmp) / "coreml", dry_run=True)
            self.assertEqual(coreml_meta["status"], "planned_dry_run")

    def test_latency_benchmark_smoke_and_cli_zero_torch(self) -> None:
        self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50.0), 3.0)
        self.assertGreater(measure_rss_mb(), 0.0)

        report = run_latency_benchmark(
            pairs=("en", "ja", "zh"),
            chunk_lengths=(3, 6, 12, 20),
            warmup=2,
            iterations=10,
            engine_name="smoke_unit_test",
        )
        self.assertEqual(len(report.buckets), 12)  # 3 langs x 4 chunk lengths
        for b in report.buckets:
            self.assertLessEqual(b.p50_ms, b.p95_ms)
            self.assertLessEqual(b.p95_ms, b.p99_ms)
            self.assertGreater(b.throughput_sps, 0.0)

        md = report.to_markdown()
        self.assertIn("| Pair | Chunk Len |", md)
        self.assertIn("`en→vi`", md)
        self.assertIn("`ja→vi`", md)
        self.assertIn("`zh→vi`", md)

        # CLI lazy-import check: importing cli + running `translate` must NEVER load torch/transformers/fastapi
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import trans2vn.cli as cli; "
                    "rc = cli.main(['translate', '--src-lang', 'zh', '我們來測試一下翻譯速度吧。']); "
                    "assert rc == 0; "
                    "banned = [m for m in ('torch', 'transformers', 'fastapi') if m in sys.modules]; "
                    "assert not banned, f'Banned modules imported: {banned}'"
                ),
            ],
            cwd=str(REPO_ROOT),
            env={"PYTHONPATH": str(REPO_ROOT / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")


if __name__ == "__main__":
    unittest.main()
