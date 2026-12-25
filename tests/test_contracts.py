"""Contract tests validating JSON schemas in contracts/ against canonical payloads."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"


def _load_schema(name: str) -> dict:
    return json.loads((CONTRACTS / name).read_text(encoding="utf-8"))


class TestContracts(unittest.TestCase):
    def test_protocol_schema_valid_frames(self) -> None:
        schema = _load_schema("protocol.schema.json")
        valid_frames = [
            {"t": "auth", "k": "secret-token", "v": 1},
            {"t": "ok", "lanes": ["nmt", "asr"], "max_asr": 2},
            {"t": "p", "ts": 1735140000},
            {"t": "q", "ts": 1735140000},
            {"t": "ctx", "sid": "yt_abc123", "dom": "anime", "reg": "anh-em", "gl": [["Sensei", "Thầy"]]},
            {"t": "ctx", "sid": "yt_abc123", "ok": 1},
            {"t": "tr", "q": 1, "l": 0, "sid": "yt_abc123", "s": "Hello world"},
            {"t": "tr", "q": 1, "l": 1, "o": "Xin chào thế giới", "ms": 8.5, "c": 0},
            {"t": "b", "q": 2, "l": 2, "sid": "yt_abc123", "c": [[101, "こんにちは"], [102, "始めましょう"]]},
            {"t": "b", "q": 2, "l": 2, "c": [[101, "Xin chào"], [102, "Bắt đầu thôi"]], "ms": 14.2},
            {"t": "cap", "q": 3, "f": 1, "l": 3, "s": "大家好", "o": "Chào mọi người", "ams": 130.0, "nms": 7.5},
            {"t": "err", "q": 4, "code": "ERR_ASR_CAPACITY", "msg": "ASR slots full"},
        ]
        for frame in valid_frames:
            with self.subTest(frame=frame):
                jsonschema.validate(instance=frame, schema=schema)

    def test_protocol_batch_forbids_timestamps_in_cues(self) -> None:
        """Hard Invariant: batch frame 'b' ONLY carries [cueId, text], NEVER [startMs, endMs, text]."""
        schema = _load_schema("protocol.schema.json")
        bad_batch = {"t": "b", "q": 2, "l": 1, "c": [[101, 1000, 2500, "Hello"]]}
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(instance=bad_batch, schema=schema)

    def test_caption_ir_schema(self) -> None:
        schema = _load_schema("caption_ir.schema.json")
        sample = {
            "videoId": "yt_xyz",
            "format": "json3",
            "srcLang": "ja",
            "cues": [
                {"id": 0, "startMs": 1200, "endMs": 3500, "text": "皆さんこんにちは", "isRolling": False, "speaker": "N"},
            ],
        }
        jsonschema.validate(instance=sample, schema=schema)

    def test_endpoints_schema(self) -> None:
        schema = _load_schema("endpoints.schema.json")
        registry = {
            "version": 1,
            "ttlSec": 300,
            "endpoints": [
                {"id": "local", "url": "ws://127.0.0.1:8765", "priority": 1, "lanes": ["nmt", "asr"], "audioCodec": "pcm16", "healthy": True},
                {"id": "home", "url": "wss://home.example.com/ws", "priority": 2, "lanes": ["nmt", "asr"], "audioCodec": "opus", "healthy": True},
                {"id": "oci", "url": "wss://oci.example.com/ws", "priority": 3, "lanes": ["nmt", "asr"], "audioCodec": "opus", "healthy": True},
            ],
        }
        jsonschema.validate(instance=registry, schema=schema)


if __name__ == "__main__":
    unittest.main()
