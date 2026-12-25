"""End-to-end integration tests & repository-wide Hard Invariant enforcement (T5)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import unicodedata
import unittest
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trans2vn.data import (  # noqa: E402
    Cue,
    merge_clauses,
    parse_subtitle,
    serialize_vtt,
    split_translated_clauses,
)
from trans2vn.inference.translator import TranslatorEngine  # noqa: E402
from trans2vn.serve.asr_adapter import StubStreamingASR  # noqa: E402
from trans2vn.serve.protocol import BINARY_PCM16_LOCAL, pack_binary_frame  # noqa: E402
from trans2vn.serve.ws_server import BulkheadScheduler, ProtocolSessionHandler, ServerConfig  # noqa: E402


class TestEndToEndIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_mode_a_subtitle_to_ws_batch_to_vtt_e2e(self) -> None:
        """Full Mode A pipeline: TW Chinese VTT -> IR -> Clause Merge -> WS batch (no timestamps) -> VTT."""
        protocol_schema = json.loads((ROOT / "contracts" / "protocol.schema.json").read_text(encoding="utf-8"))
        tw_vtt = (
            "WEBVTT\n\n"
            "00:00:01.000 --> 00:00:03.200\n"
            "這個影片介紹一個非常好用的軟體。\n\n"
            "00:00:03.500 --> 00:00:06.000\n"
            "喜歡這期影片的話記得按讚訂閱喔！\n"
        )
        cues = parse_subtitle(tw_vtt, fmt="vtt")
        self.assertEqual(len(cues), 2)
        local_timestamps = {c.id: (c.start_ms, c.end_ms) for c in cues}

        clauses = merge_clauses(cues)
        self.assertEqual(len(clauses), 2)

        cfg = ServerConfig(auth_token="e2e-secret", permessage_deflate=False, max_asr_sessions=1)
        engine = TranslatorEngine(sample_dir=ROOT / "data" / "sample")
        scheduler = BulkheadScheduler(nmt_workers=2, max_asr_sessions=1)
        handler = ProtocolSessionHandler(
            translator=engine,
            scheduler=scheduler,
            config=cfg,
            asr_backend=StubStreamingASR(),
            is_local_client=True,
        )

        try:
            # 1. Authenticate
            auth_req = {"t": "auth", "k": "e2e-secret", "v": 1}
            jsonschema.validate(auth_req, protocol_schema)
            auth_resps = await handler.handle_message(json.dumps(auth_req))
            self.assertEqual(len(auth_resps), 1)
            auth_obj = auth_resps[0]
            jsonschema.validate(auth_obj, protocol_schema)
            self.assertEqual(auth_obj["t"], "ok")

            # 2. Initialize Session Context (Vietnamese vlog register)
            ctx_req = {"t": "ctx", "sid": "yt_tw_demo", "dom": "vlog", "reg": "minh-ban", "gl": [["軟體", "phần mềm"]]}
            jsonschema.validate(ctx_req, protocol_schema)
            ctx_resp = (await handler.handle_message(json.dumps(ctx_req)))[0]
            jsonschema.validate(ctx_resp, protocol_schema)
            self.assertEqual(ctx_resp["ok"], 1)

            # 3. Heartbeat 25s check
            ping_req = {"t": "p", "ts": 1735140025}
            pong_resp = (await handler.handle_message(json.dumps(ping_req)))[0]
            jsonschema.validate(pong_resp, protocol_schema)
            self.assertEqual(pong_resp, {"t": "q", "ts": 1735140025})

            # 4. Batch translate ONLY [clauseIdx, text] — NO timestamps over wire!
            batch_req = {"t": "b", "q": 10, "l": 3, "sid": "yt_tw_demo", "c": [[i, cl.text] for i, cl in enumerate(clauses)]}
            jsonschema.validate(batch_req, protocol_schema)
            batch_resp = (await handler.handle_message(json.dumps(batch_req)))[0]
            jsonschema.validate(batch_resp, protocol_schema)
            self.assertEqual(len(batch_resp["c"]), 2)

            # 5. Reassemble Vietnamese cues with exact original [start_ms, end_ms]
            translated_cues: list[Cue] = []
            for idx, vi_text in batch_resp["c"]:
                self.assertTrue(unicodedata.is_normalized("NFC", vi_text))
                for cid, part_text in split_translated_clauses(clauses[idx], vi_text):
                    s_ms, e_ms = local_timestamps[cid]
                    translated_cues.append(Cue(id=cid, start_ms=s_ms, end_ms=e_ms, text=part_text))

            out_vtt = serialize_vtt(translated_cues)
            self.assertIn("00:00:01.000 --> 00:00:03.200", out_vtt)
            self.assertIn("00:00:03.500 --> 00:00:06.000", out_vtt)
            self.assertIn("phần mềm", out_vtt.lower())

            # 6. Mode B local PCM16 binary frame test (6-byte header)
            pcm_payload = b"\x00\x20\x00\xe0" * 1280
            frame = pack_binary_frame(BINARY_PCM16_LOCAL, 1, 99, pcm_payload)
            cap_resps = await handler.handle_message(frame)
            for cap_obj in cap_resps:
                jsonschema.validate(cap_obj, protocol_schema)
        finally:
            await handler.close()
            scheduler.shutdown()


class TestRepositoryHardInvariants(unittest.TestCase):
    def test_zero_pytorch_in_serve_inference_and_sidecar(self) -> None:
        forbidden = {"torch", "transformers", "fastapi"}
        targets = [
            *list((ROOT / "src" / "trans2vn" / "serve").rglob("*.py")),
            *list((ROOT / "src" / "trans2vn" / "inference").rglob("*.py")),
            ROOT / "clients" / "desktop" / "sidecar_launcher.py",
        ]
        self.assertGreater(len(targets), 0)
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden, f"Forbidden import {top} in {path}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden, f"Forbidden import {top} in {path}")

    def test_atomic_commit_safety_script_passes(self) -> None:
        res = subprocess.run(
            ["bash", str(ROOT / ".agents" / "skills" / "atomic-commit" / "scripts" / "check_commit_safety.sh")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)

    def test_handoff_and_plan_files_exist(self) -> None:
        required = [
            ROOT / "AGENTS.md",
            ROOT / ".handoff" / "STATE.md",
            ROOT / ".handoff" / "TASKS.md",
            ROOT / ".handoff" / "DECISIONS.md",
            ROOT / ".handoff" / "LOG.md",
            ROOT / ".agents" / "skills" / "atomic-commit" / "SKILL.md",
            ROOT / "plans" / "README.md",
            ROOT / "plans" / "tech-stack.md",
        ]
        for p in required:
            self.assertTrue(p.is_file(), f"Missing required project file: {p}")


if __name__ == "__main__":
    unittest.main()
