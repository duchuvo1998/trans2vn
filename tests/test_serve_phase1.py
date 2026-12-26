"""Phase 1 Serving & Zero-PyTorch Inference test suite (`T1`).

Verifies:
- Hard Invariant #1: Zero PyTorch / Transformers / FastAPI AST & runtime imports in `inference/` and `serve/`.
- Session Memory bounded footprint (~10 KB/video), rolling window, TTL & LRU eviction.
- TranslatorEngine: OpenCC + NFC normalization, bounded LRU cache keyed by (src_lang, dom, reg, blake2b_64),
  sliding-window context, glossary post-consistency, and length bucketing in `translate_batch`.
- Protocol 6-byte binary header & JSON frames validated 100% against `contracts/protocol.schema.json`.
- Async `ProtocolSessionHandler`: auth handshake & `ERR_UNAUTHORIZED`, heartbeat `p`/`q`, `ctx`, `tr`,
  batch `b` (`[cueId, text]` only), binary audio -> `cap`, Bulkhead Heavy Lane `ERR_ASR_CAPACITY` isolation
  without blocking Fast Lane NMT, and FairPlay/CORS >3s silence -> `ERR_DRM_SILENCE`.
- Deployment artifacts (`configs/serve_oracle_a1.yaml`, `deploy/*`, CF Worker JSON vs `endpoints.schema.json`).
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import unicodedata
import unittest
from pathlib import Path

import jsonschema

from trans2vn.inference.session_memory import SessionMemoryStore
from trans2vn.inference.translator import (
    BoundedLRUCache,
    CTranslate2Backend,
    TranslationBackend,
    TranslatorEngine,
    make_cache_key,
)
from trans2vn.serve.asr_adapter import EnergyVAD, SilenceDetector, StubStreamingASR
from trans2vn.serve.protocol import (
    BINARY_EOU_FLUSH,
    BINARY_HEADER_SIZE,
    BINARY_OPUS_AUDIO,
    BINARY_PCM16_LOCAL,
    ERR_ASR_CAPACITY,
    ERR_BAD_FRAME,
    ERR_DRM_SILENCE,
    ERR_UNAUTHORIZED,
    ProtocolError,
    encode_json_frame,
    pack_binary_frame,
    unpack_binary_frame,
)
from trans2vn.serve.ws_server import (
    BulkheadScheduler,
    ProtocolSessionHandler,
    ServerConfig,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"
PROTOCOL_SCHEMA = json.loads((CONTRACTS / "protocol.schema.json").read_text(encoding="utf-8"))
ENDPOINTS_SCHEMA = json.loads((CONTRACTS / "endpoints.schema.json").read_text(encoding="utf-8"))

FORBIDDEN_RUNTIME_MODULES = {"torch", "transformers", "fastapi"}


class _RecordingBackend(TranslationBackend):
    """Spy backend to assert length-bucketing batch order and packed context formatting."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def translate_packed(
        self,
        src_lang: str,
        packed_inputs: list[str],
        raw_sources: list[str],
        dom: str = "general",
        reg: str = "auto",
    ) -> list[str]:
        self.calls.append(list(packed_inputs))
        return [f"VI:{s}" for s in raw_sources]


class TestZeroPyTorchHardInvariant(unittest.TestCase):
    def test_ast_zero_forbidden_imports_in_inference_and_serve(self) -> None:
        targets = [
            ROOT / "src" / "trans2vn" / "inference",
            ROOT / "src" / "trans2vn" / "serve",
        ]
        checked_files = 0
        for folder in targets:
            for py_file in sorted(folder.rglob("*.py")):
                checked_files += 1
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root_pkg = alias.name.split(".")[0]
                            self.assertNotIn(
                                root_pkg,
                                FORBIDDEN_RUNTIME_MODULES,
                                f"Forbidden import {alias.name!r} in {py_file}",
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        root_pkg = node.module.split(".")[0]
                        self.assertNotIn(
                            root_pkg,
                            FORBIDDEN_RUNTIME_MODULES,
                            f"Forbidden from-import {node.module!r} in {py_file}",
                        )
        self.assertGreaterEqual(checked_files, 7)

    def test_runtime_sys_modules_clean(self) -> None:
        for mod in FORBIDDEN_RUNTIME_MODULES:
            self.assertNotIn(mod, sys.modules, f"{mod} must never be imported at runtime")


class TestSessionMemoryAndTranslator(unittest.TestCase):
    def test_session_memory_bounds_ttl_and_lru(self) -> None:
        clock = [100.0]
        store = SessionMemoryStore(max_sessions=2, ttl_sec=30.0, max_prev=3, time_fn=lambda: clock[0])

        ctx = store.upsert("vid_1", dom="anime", reg="anh-em", gl=[["Sensei", "Thầy"], ["Senpai", "Đàn anh"]])
        self.assertEqual(ctx.dom, "anime")
        self.assertEqual(ctx.reg, "anh-em")
        self.assertEqual(ctx.gl, [("Sensei", "Thầy"), ("Senpai", "Đàn anh")])

        for i in range(5):
            store.record_turn("vid_1", f"Sentence {i}", f"Câu {i}")
        self.assertEqual(list(ctx.prev_sentences), ["Sentence 2", "Sentence 3", "Sentence 4"])
        self.assertLess(ctx.estimate_bytes(), 10_240)  # Bounded under 10 KB/video

        # Max sessions LRU eviction
        store.upsert("vid_2", dom="tech")
        store.upsert("vid_3", dom="vlog")
        self.assertEqual(len(store), 2)
        self.assertIsNone(store.get("vid_1"))
        self.assertIsNotNone(store.get("vid_2"))
        self.assertIsNotNone(store.get("vid_3"))

        # TTL eviction
        clock[0] = 140.0
        self.assertIsNone(store.get("vid_2"))
        self.assertEqual(store.evict_expired(), 1)
        self.assertEqual(len(store), 0)

    def test_lru_cache_key_and_eviction(self) -> None:
        k1 = make_cache_key("en", "vlog", "minh-ban", "Hello world")
        k2 = make_cache_key("en", "tech", "toi-ban", "Hello world")
        self.assertNotEqual(k1, k2)
        self.assertEqual(len(k1[3]), 8)  # blake2b 64-bit digest

        cache = BoundedLRUCache(maxsize=2)
        cache.put(k1, "A")
        cache.put(k2, "B")
        self.assertEqual(cache.get(k1), "A")  # refreshes k1
        k3 = make_cache_key("ja", "anime", "auto", "こんにちは")
        cache.put(k3, "C")  # evicts k2
        self.assertIsNone(cache.get(k2))
        self.assertEqual(cache.get(k1), "A")
        self.assertEqual(cache.get(k3), "C")

    def test_translator_opencc_nfc_cache_and_glossary(self) -> None:
        engine = TranslatorEngine(lru_cache_size=100)
        engine.session_memory.upsert("yt_zh", dom="vlog", reg="minh-ban", gl=[["Sensei", "Thầy"]])

        # Traditional Chinese (from data/sample/train.jsonl) normalized through OpenCC -> exact hit
        r1 = engine.translate_single("這個影片介紹一個非常好用的軟體。", src_lang="zh", sid="yt_zh")
        self.assertFalse(r1.cache_hit)
        self.assertEqual(r1.src_lang, "zh")
        self.assertEqual(r1.lang_code, 3)
        self.assertEqual(r1.text, unicodedata.normalize("NFC", r1.text))
        self.assertIn("phần mềm", r1.text)

        # Traditional vs Simplified Chinese sharing identical OpenCC-normalized LRU cache key
        t_trad = engine.translate_single("這個軟體和這個影片", src_lang="zh", sid="yt_zh")
        self.assertFalse(t_trad.cache_hit)
        t_simp = engine.translate_single("这个软件和这个视频", src_lang="zh", sid="yt_zh")
        self.assertTrue(t_simp.cache_hit)
        self.assertEqual(t_simp.text, t_trad.text)

        # Glossary post-consistency enforcement
        r3 = engine.translate_single("Hello Sensei, welcome!", src_lang="en", sid="yt_zh")
        self.assertIn("Thầy", r3.text)

    def test_translator_batch_length_bucketing_and_context(self) -> None:
        spy = _RecordingBackend()
        engine = TranslatorEngine(backend=spy, max_bucket_size=2)
        engine.session_memory.upsert("vid_b", dom="anime", reg="anh-em", gl=[["Sensei", "Thầy"]])

        cues = [
            (10, "A very long subtitle line to force bucketing reorder in the batch"),
            (11, "Short"),
            (12, "Medium length line for Sensei"),
        ]
        res = engine.translate_batch(cues, src_lang="en", sid="vid_b")
        # Original cue ordering & IDs preserved despite internal length bucketing
        self.assertEqual([cid for cid, _ in res.cues], [10, 11, 12])
        self.assertEqual(res.cues[1][1], "VI:Short")
        self.assertIn("Thầy", res.cues[2][1])

        # Verify length bucketing split 3 items into 2 calls (bucket of 2 shorter + bucket of 1 longer)
        self.assertEqual(len(spy.calls), 2)
        self.assertEqual(len(spy.calls[0]), 2)
        self.assertEqual(len(spy.calls[1]), 1)
        self.assertLessEqual(len(spy.calls[0][0]), len(spy.calls[0][1]))
        # Context tokens packed properly
        self.assertTrue(all("<dom:anime>" in p and "<reg:anh-em>" in p and "<cur>" in p for p in spy.calls[0]))

    def test_ct2_model_meta_autodetects_stock_opus_vs_finetuned(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Stock OPUS-MT layout (source.spm + target.spm, no spm.model) -> raw input format
            stock_dir = root / "stock"
            stock_dir.mkdir()
            (stock_dir / "source.spm").write_bytes(b"")
            (stock_dir / "target.spm").write_bytes(b"")
            self.assertEqual(CTranslate2Backend._load_model_meta(stock_dir)["input_format"], "raw")

            # Fine-tuned Trans2VN layout (unified spm.model) -> packed context format
            ft_dir = root / "finetuned"
            ft_dir.mkdir()
            (ft_dir / "spm.model").write_bytes(b"")
            self.assertEqual(CTranslate2Backend._load_model_meta(ft_dir)["input_format"], "packed")

            # Explicit trans2vn_meta.json overrides autodetection
            meta_dir = root / "custom"
            meta_dir.mkdir()
            (meta_dir / "trans2vn_meta.json").write_text(
                json.dumps({"input_format": "raw", "source_prefix": ">>vie<< "}),
                encoding="utf-8",
            )
            loaded = CTranslate2Backend._load_model_meta(meta_dir)
            self.assertEqual(loaded["input_format"], "raw")
            self.assertEqual(loaded["source_prefix"], ">>vie<< ")


class TestProtocolBinaryAndAudio(unittest.TestCase):
    def test_binary_header_pack_unpack_roundtrip(self) -> None:
        payload = b"\x11\x22\x33\x44"
        raw = pack_binary_frame(BINARY_OPUS_AUDIO, 2, 123456, payload)
        self.assertEqual(len(raw), BINARY_HEADER_SIZE + len(payload))
        frame = unpack_binary_frame(raw)
        self.assertEqual(frame.msg_type, BINARY_OPUS_AUDIO)
        self.assertEqual(frame.lang_flags, 2)
        self.assertEqual(frame.seq_id, 123456)
        self.assertEqual(frame.payload, payload)

    def test_binary_header_rejects_short_or_invalid(self) -> None:
        with self.assertRaises(ProtocolError) as cm:
            unpack_binary_frame(b"\x01\x01\x00")
        self.assertEqual(cm.exception.code, ERR_BAD_FRAME)

        with self.assertRaises(ProtocolError):
            unpack_binary_frame(b"\x99\x01\x00\x00\x00\x00")

    def test_vad_and_silence_detector(self) -> None:
        vad = EnergyVAD(rms_threshold=250.0)
        silence_1s = b"\x00\x00" * 16_000
        loud_chunk = (b"\x00\x20" + b"\x00\xe0") * 160  # high amplitude alternating
        self.assertFalse(vad.is_speech(silence_1s))
        self.assertTrue(vad.is_speech(loud_chunk))

        det = SilenceDetector(threshold_sec=3.0)
        self.assertFalse(det.observe(silence_1s))  # 1.0s
        self.assertFalse(det.observe(silence_1s))  # 2.0s
        self.assertFalse(det.observe(silence_1s))  # 3.0s (not strictly > 3.0s)
        self.assertTrue(det.observe(b"\x00\x00" * 1_600))  # 3.1s -> triggers DRM silence!
        # Does not spam repeatedly in the same silence streak
        self.assertFalse(det.observe(silence_1s))


class TestAsyncProtocolSessionHandler(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.config = ServerConfig(
            auth_token="super-secret-token",
            max_asr_sessions=2,
            nmt_workers=2,
            lru_cache_size=1000,
            permessage_deflate=False,
            heartbeat_sec=25,
            drm_silence_sec=3.0,
        )
        self.translator = TranslatorEngine(lru_cache_size=self.config.lru_cache_size)
        self.scheduler = BulkheadScheduler(
            nmt_workers=self.config.nmt_workers,
            max_asr_sessions=self.config.max_asr_sessions,
        )
        self.asr_backend = StubStreamingASR()

    async def asyncTearDown(self) -> None:
        self.scheduler.shutdown(wait=False)

    def _assert_valid_protocol_frames(self, frames: list[dict]) -> None:
        for frame in frames:
            jsonschema.validate(instance=frame, schema=PROTOCOL_SCHEMA)

    def _new_handler(self, is_local: bool = False) -> ProtocolSessionHandler:
        return ProtocolSessionHandler(
            translator=self.translator,
            scheduler=self.scheduler,
            config=self.config,
            asr_backend=self.asr_backend,
            is_local_client=is_local,
        )

    async def test_auth_rejection_and_success_and_heartbeat(self) -> None:
        # 1. Wrong token -> ERR_UNAUTHORIZED
        h_bad = self._new_handler()
        res = await h_bad.handle_message(encode_json_frame({"t": "auth", "k": "wrong-token", "v": 1}))
        self._assert_valid_protocol_frames(res)
        self.assertEqual(res[0]["t"], "err")
        self.assertEqual(res[0]["code"], ERR_UNAUTHORIZED)
        self.assertTrue(h_bad.should_close)

        # 2. Sending 'tr' before auth -> ERR_UNAUTHORIZED
        h_unauth = self._new_handler()
        res2 = await h_unauth.handle_message(encode_json_frame({"t": "tr", "q": 1, "l": 1, "s": "Hello"}))
        self._assert_valid_protocol_frames(res2)
        self.assertEqual(res2[0]["code"], ERR_UNAUTHORIZED)
        self.assertTrue(h_unauth.should_close)

        # 3. Valid auth -> 'ok' + Heartbeat 'p' -> 'q'
        h = self._new_handler()
        ok_res = await h.handle_message(encode_json_frame({"t": "auth", "k": "super-secret-token", "v": 1}))
        self._assert_valid_protocol_frames(ok_res)
        self.assertEqual(ok_res[0], {"t": "ok", "lanes": ["nmt", "asr"], "max_asr": 2})

        pong_res = await h.handle_message(encode_json_frame({"t": "p", "ts": 1735140025}))
        self._assert_valid_protocol_frames(pong_res)
        self.assertEqual(pong_res[0], {"t": "q", "ts": 1735140025})
        await h.close()

    async def test_ctx_single_and_batch_translation_protocol(self) -> None:
        h = self._new_handler()
        await h.handle_message(encode_json_frame({"t": "auth", "k": "super-secret-token", "v": 1}))

        # Session context init
        ctx_res = await h.handle_message(
            encode_json_frame({"t": "ctx", "sid": "yt_demo1", "dom": "vlog", "reg": "minh-ban", "gl": [["CPU", "CPU"]]})
        )
        self._assert_valid_protocol_frames(ctx_res)
        self.assertEqual(ctx_res[0], {"t": "ctx", "sid": "yt_demo1", "ok": 1})

        # Single translate: cache miss -> hit
        tr_req = encode_json_frame(
            {"t": "tr", "q": 10, "l": 0, "sid": "yt_demo1", "s": "Welcome back to the channel everyone!"}
        )
        r1 = await h.handle_message(tr_req)
        self._assert_valid_protocol_frames(r1)
        self.assertEqual(r1[0]["t"], "tr")
        self.assertEqual(r1[0]["q"], 10)
        self.assertEqual(r1[0]["l"], 1)
        self.assertEqual(r1[0]["c"], 0)
        self.assertIn("Chào mừng", r1[0]["o"])

        r2 = await h.handle_message(tr_req)
        self._assert_valid_protocol_frames(r2)
        self.assertEqual(r2[0]["c"], 1)
        self.assertEqual(r2[0]["o"], r1[0]["o"])

        # Batch [cueId, text] succeeds
        b_res = await h.handle_message(
            encode_json_frame(
                {
                    "t": "b",
                    "q": 11,
                    "l": 2,
                    "sid": "yt_demo1",
                    "c": [
                        [101, "皆さんこんにちは、今日の動画へようこそ！"],
                        [102, "コメント欄で教えてくださいね。"],
                    ],
                }
            )
        )
        self._assert_valid_protocol_frames(b_res)
        self.assertEqual(b_res[0]["t"], "b")
        self.assertEqual(b_res[0]["l"], 2)
        self.assertEqual([item[0] for item in b_res[0]["c"]], [101, 102])
        self.assertIn("Chào cả nhà", b_res[0]["c"][0][1])

        # Batch with timestamps [cueId, startMs, endMs, text] MUST be rejected (Hard Invariant #4)
        bad_b = await h.handle_message(
            encode_json_frame({"t": "b", "q": 12, "l": 1, "c": [[101, 0, 1500, "Hello"]]})
        )
        self._assert_valid_protocol_frames(bad_b)
        self.assertEqual(bad_b[0]["t"], "err")
        self.assertEqual(bad_b[0]["code"], ERR_BAD_FRAME)
        self.assertEqual(bad_b[0]["q"], 12)
        await h.close()

    async def test_binary_audio_frame_and_pcm16_locality_rule(self) -> None:
        # Remote client: Opus succeeds, PCM16 rejected
        remote = self._new_handler(is_local=False)
        await remote.handle_message(encode_json_frame({"t": "auth", "k": "super-secret-token", "v": 1}))

        pcm_rejected = await remote.handle_message(pack_binary_frame(BINARY_PCM16_LOCAL, 1, 1, b"\x00\x20" * 320))
        self._assert_valid_protocol_frames(pcm_rejected)
        self.assertEqual(pcm_rejected[0]["code"], ERR_BAD_FRAME)

        opus_frame = pack_binary_frame(BINARY_OPUS_AUDIO, 1, 2, b"TEXT:Welcome back to the channel everyone!")
        partial = await remote.handle_message(opus_frame)
        self._assert_valid_protocol_frames(partial)
        self.assertEqual(partial[0]["t"], "cap")
        self.assertEqual(partial[0]["f"], 0)
        self.assertEqual(partial[0]["l"], 1)
        self.assertIn("Chào mừng", partial[0]["o"])

        flush = await remote.handle_message(pack_binary_frame(BINARY_EOU_FLUSH, 1, 3, b""))
        self._assert_valid_protocol_frames(flush)
        self.assertEqual(flush[0]["t"], "cap")
        self.assertEqual(flush[0]["f"], 1)
        await remote.close()

        # Local client (ws://127.0.0.1): PCM16 allowed
        local = self._new_handler(is_local=True)
        await local.handle_message(encode_json_frame({"t": "auth", "k": "super-secret-token", "v": 1}))
        loud_pcm = (b"\x00\x20" + b"\x00\xe0") * 160
        local_cap = await local.handle_message(pack_binary_frame(BINARY_PCM16_LOCAL, 3, 7, loud_pcm))
        self._assert_valid_protocol_frames(local_cap)
        self.assertEqual(local_cap[0]["t"], "cap")
        self.assertEqual(local_cap[0]["l"], 3)
        await local.close()

    async def test_heavy_lane_bulkhead_capacity_isolation(self) -> None:
        """Filling all 2 Heavy Lane ASR slots triggers ERR_ASR_CAPACITY for 3rd audio client while Fast Lane NMT stays responsive."""
        c1, c2, c3 = self._new_handler(), self._new_handler(), self._new_handler()
        for c in (c1, c2, c3):
            await c.handle_message(encode_json_frame({"t": "auth", "k": "super-secret-token", "v": 1}))

        audio = pack_binary_frame(BINARY_OPUS_AUDIO, 1, 1, b"TEXT:Welcome back to the channel everyone!")
        r1 = await c1.handle_message(audio)
        r2 = await c2.handle_message(audio)
        self._assert_valid_protocol_frames(r1 + r2)
        self.assertEqual(r1[0]["t"], "cap")
        self.assertEqual(r2[0]["t"], "cap")
        self.assertEqual(self.scheduler.active_asr_slots, 2)

        # 3rd client hits Heavy Lane bulkhead limit -> immediate ERR_ASR_CAPACITY
        r3 = await c3.handle_message(pack_binary_frame(BINARY_OPUS_AUDIO, 1, 99, b"TEXT:Hello"))
        self._assert_valid_protocol_frames(r3)
        self.assertEqual(r3[0]["t"], "err")
        self.assertEqual(r3[0]["code"], ERR_ASR_CAPACITY)
        self.assertEqual(r3[0]["q"], 99)

        # Fast Lane NMT MUST continue working with zero blocking even while Heavy Lane is 100% full!
        fast_nmt = await c3.handle_message(
            encode_json_frame({"t": "tr", "q": 50, "l": 1, "s": "Do not forget to like and subscribe."})
        )
        self._assert_valid_protocol_frames(fast_nmt)
        self.assertEqual(fast_nmt[0]["t"], "tr")
        self.assertIn("đăng ký", fast_nmt[0]["o"])

        # Releasing c1 frees 1 Heavy Lane slot so c3 can now stream audio
        await c1.close()
        self.assertEqual(self.scheduler.active_asr_slots, 1)
        r3_retry = await c3.handle_message(audio)
        self._assert_valid_protocol_frames(r3_retry)
        self.assertEqual(r3_retry[0]["t"], "cap")

        await c2.close()
        await c3.close()
        self.assertEqual(self.scheduler.active_asr_slots, 0)

    async def test_drm_silence_over_3_seconds_emits_err_drm_silence(self) -> None:
        h = self._new_handler(is_local=True)
        await h.handle_message(encode_json_frame({"t": "auth", "k": "super-secret-token", "v": 1}))

        # Send four 1-second zero PCM16 chunks (total 4.0s > 3.0s threshold)
        zero_1s = b"\x00\x00" * 16_000
        observed_errors: list[dict] = []
        for seq in range(1, 5):
            resp = await h.handle_message(pack_binary_frame(BINARY_PCM16_LOCAL, 1, seq, zero_1s))
            self._assert_valid_protocol_frames(resp)
            observed_errors.extend(resp)

        self.assertEqual(len(observed_errors), 1)
        self.assertEqual(observed_errors[0]["t"], "err")
        self.assertEqual(observed_errors[0]["code"], ERR_DRM_SILENCE)
        self.assertEqual(observed_errors[0]["q"], 4)
        await h.close()

    async def test_no_asr_backend_disables_asr_lane_instead_of_faking_transcripts(self) -> None:
        h = ProtocolSessionHandler(
            translator=self.translator,
            scheduler=BulkheadScheduler(nmt_workers=2, max_asr_sessions=0),
            config=self.config,
            asr_backend=None,
            is_local_client=True,
        )
        ok_res = await h.handle_message(encode_json_frame({"t": "auth", "k": "super-secret-token", "v": 1}))
        self._assert_valid_protocol_frames(ok_res)
        self.assertEqual(ok_res[0], {"t": "ok", "lanes": ["nmt"], "max_asr": 0})

        loud_pcm = (b"\x00\x20" + b"\x00\xe0") * 160
        audio_res = await h.handle_message(pack_binary_frame(BINARY_PCM16_LOCAL, 1, 77, loud_pcm))
        self._assert_valid_protocol_frames(audio_res)
        self.assertEqual(audio_res[0]["t"], "err")
        self.assertEqual(audio_res[0]["code"], ERR_ASR_CAPACITY)
        self.assertEqual(audio_res[0]["q"], 77)
        await h.close()


class TestConfigAndDeploymentArtifacts(unittest.TestCase):
    def test_oracle_a1_yaml_config(self) -> None:
        cfg = ServerConfig.from_yaml(ROOT / "configs" / "serve_oracle_a1.yaml")
        self.assertEqual(cfg.max_asr_sessions, 2)
        self.assertEqual(cfg.nmt_intra_threads, 1)
        self.assertEqual(cfg.nmt_inter_threads, 1)
        self.assertEqual(cfg.lru_cache_size, 50_000)
        self.assertFalse(cfg.permessage_deflate)
        self.assertEqual(cfg.heartbeat_sec, 25)

    def test_server_config_forbids_permessage_deflate(self) -> None:
        with self.assertRaises(ValueError):
            ServerConfig(permessage_deflate=True)

    def test_deploy_files_invariants_and_cf_worker_schema(self) -> None:
        dockerfile = (ROOT / "deploy" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn('pip install --no-cache-dir ".[serve]"', dockerfile)
        non_comment_docker = "\n".join(
            line for line in dockerfile.splitlines() if not line.lstrip().startswith("#")
        ).lower()
        for forbidden in ("torch", "transformers", "fastapi"):
            self.assertNotIn(forbidden, non_comment_docker)

        compose = (ROOT / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("CLOUDFLARE_TUNNEL_TOKEN", compose)
        self.assertIn("cloudflared", compose)

        nginx = (ROOT / "deploy" / "nginx.conf").read_text(encoding="utf-8")
        self.assertIn("proxy_read_timeout 3600s;", nginx)
        self.assertIn("proxy_send_timeout 3600s;", nginx)

        caddy = (ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")
        self.assertIn("reverse_proxy", caddy)

        worker_path = ROOT / "deploy" / "cf-worker" / "worker.js"
        wrangler_path = ROOT / "deploy" / "cf-worker" / "wrangler.toml"
        self.assertTrue(wrangler_path.exists())

        # Syntax check CF Worker with Node and validate its DEFAULT_REGISTRY against contracts/endpoints.schema.json
        chk = subprocess.run(["node", "--check", str(worker_path)], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        eval_cmd = [
            "node",
            "--input-type=module",
            "-e",
            f"import {{ DEFAULT_REGISTRY }} from '{worker_path.as_uri()}'; console.log(JSON.stringify(DEFAULT_REGISTRY));",
        ]
        out = subprocess.run(eval_cmd, capture_output=True, text=True, check=True)
        registry = json.loads(out.stdout)
        jsonschema.validate(instance=registry, schema=ENDPOINTS_SCHEMA)


if __name__ == "__main__":
    unittest.main()
