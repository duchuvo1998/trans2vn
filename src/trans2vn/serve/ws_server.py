"""Async Zero-PyTorch WebSocket Server with Bulkhead 2-Lane Scheduler.

Hard Invariants (AGENTS.md #1, #4):
- ZERO imports of `torch`, `transformers`, or `fastapi`.
- `permessage-deflate` is STRICTLY DISABLED (`compression=None`).
- Heartbeat 25s (`{"t":"p"}` <-> `{"t":"q"}`).
- Token Auth handshake `{"t":"auth","k":"...","v":1}` before any NMT/ASR work.
- Batch `b` ONLY carries `[cueId, text]` (no timestamps).
- Bulkhead 2-lane isolation: Fast Lane NMT (`ThreadPoolExecutor`) isolated from Heavy Lane ASR (`Semaphore(max_asr)`),
  returning `ERR_ASR_CAPACITY` immediately when Heavy Lane is full without blocking NMT.
- Transport-independent `ProtocolSessionHandler` enables full async testing without requiring `websockets` installed.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import http
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from trans2vn.inference.session_memory import SessionMemoryStore
from trans2vn.inference.translator import TranslatorEngine
from trans2vn.serve.asr_adapter import (
    SherpaOnnxASR,
    StreamingASRBackend,
    StreamingASRSession,
    StubStreamingASR,
)
from trans2vn.serve.protocol import (
    BINARY_PCM16_LOCAL,
    ERR_ASR_CAPACITY,
    ERR_BAD_FRAME,
    ERR_DRM_SILENCE,
    ERR_INTERNAL,
    ERR_UNAUTHORIZED,
    ProtocolError,
    build_audio_caption,
    build_auth_ok,
    build_ctx_ack,
    build_error,
    build_pong,
    build_translate_batch_resp,
    build_translate_single_resp,
    decode_json_frame,
    encode_json_frame,
    unpack_binary_frame,
    validate_client_auth,
    validate_client_batch,
    validate_client_ctx,
    validate_client_tr,
    validate_ping,
)

logger = logging.getLogger("trans2vn.serve")

LOCAL_HOSTS = frozenset(("127.0.0.1", "::1", "localhost"))


@dataclass(slots=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8765
    auth_token: str = ""
    max_asr_sessions: int = 2
    nmt_workers: int = 2
    nmt_intra_threads: int = 1
    nmt_inter_threads: int = 1
    lru_cache_size: int = 50_000
    permessage_deflate: bool = False
    heartbeat_sec: int = 25
    auth_timeout_sec: float = 10.0
    drm_silence_sec: float = 3.0
    session_ttl_sec: float = 1800.0
    max_sessions: int = 1024
    allow_remote_pcm16: bool = False
    model_dirs: dict[str, str] = field(default_factory=dict)
    asr_model_dir: str = ""
    asr_num_threads: int = 1

    def __post_init__(self) -> None:
        # Hard Invariant #4: permessage-deflate MUST remain disabled.
        if self.permessage_deflate:
            raise ValueError("Hard Invariant violation: permessage_deflate must be False")
        if self.max_asr_sessions < 0:
            raise ValueError("max_asr_sessions must be >= 0")
        if self.nmt_workers < 1:
            raise ValueError("nmt_workers must be >= 1")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ServerConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        srv = raw.get("server", raw)
        nmt = raw.get("nmt", {})
        asr = raw.get("asr", {})
        session = raw.get("session", {})

        auth_env = str(srv.get("auth_token_env", "TRANS2VN_AUTH_TOKEN"))
        auth_token = os.environ.get(auth_env, "") or str(srv.get("auth_token", ""))

        cfg = cls(
            host=os.environ.get("TRANS2VN_HOST", str(srv.get("host", "0.0.0.0"))),
            port=int(os.environ.get("TRANS2VN_PORT", srv.get("port", 8765))),
            auth_token=auth_token,
            max_asr_sessions=int(
                os.environ.get(
                    "TRANS2VN_MAX_ASR_SESSIONS",
                    asr.get("max_asr_sessions", srv.get("max_asr_sessions", 2)),
                )
            ),
            nmt_workers=int(os.environ.get("TRANS2VN_NMT_WORKERS", nmt.get("workers", srv.get("nmt_workers", 2)))),
            nmt_intra_threads=int(
                os.environ.get(
                    "TRANS2VN_NMT_INTRA_THREADS",
                    nmt.get("intra_threads", srv.get("nmt_intra_threads", 1)),
                )
            ),
            nmt_inter_threads=int(
                os.environ.get(
                    "TRANS2VN_NMT_INTER_THREADS",
                    nmt.get("inter_threads", srv.get("nmt_inter_threads", 1)),
                )
            ),
            lru_cache_size=int(
                os.environ.get(
                    "TRANS2VN_LRU_CACHE_SIZE",
                    nmt.get("lru_cache_size", srv.get("lru_cache_size", 50_000)),
                )
            ),
            permessage_deflate=bool(srv.get("permessage_deflate", False)),
            heartbeat_sec=int(os.environ.get("TRANS2VN_HEARTBEAT_SEC", srv.get("heartbeat_sec", 25))),
            auth_timeout_sec=float(srv.get("auth_timeout_sec", 10.0)),
            drm_silence_sec=float(asr.get("drm_silence_sec", srv.get("drm_silence_sec", 3.0))),
            session_ttl_sec=float(session.get("ttl_sec", srv.get("session_ttl_sec", 1800.0))),
            max_sessions=int(session.get("max_sessions", srv.get("max_sessions", 1024))),
            allow_remote_pcm16=bool(srv.get("allow_remote_pcm16", False)),
            model_dirs=dict(nmt.get("model_dirs", {})),
            asr_model_dir=os.environ.get("TRANS2VN_ASR_MODEL_DIR", str(asr.get("model_dir", ""))),
            asr_num_threads=int(os.environ.get("TRANS2VN_ASR_NUM_THREADS", asr.get("num_threads", 1))),
        )
        return cfg


class BulkheadScheduler:
    """Two-lane bulkhead isolating Fast Lane (NMT) from Heavy Lane (ASR).

    - Fast Lane: dedicated `ThreadPoolExecutor` for low-latency NMT (`tr`, `b`).
    - Heavy Lane: bounded `asyncio.Semaphore(max_asr_sessions)` + dedicated ASR `ThreadPoolExecutor`.
      When Heavy Lane slots are saturated, new ASR sessions fail fast with `ERR_ASR_CAPACITY`
      so Fast Lane NMT is never starved or blocked.
    """

    def __init__(self, nmt_workers: int = 2, max_asr_sessions: int = 2) -> None:
        self.nmt_workers = max(1, nmt_workers)
        self.max_asr_sessions = max(0, max_asr_sessions)
        self.nmt_executor = ThreadPoolExecutor(max_workers=self.nmt_workers, thread_name_prefix="trans2vn-nmt")
        self.asr_executor = ThreadPoolExecutor(
            max_workers=max(1, self.max_asr_sessions),
            thread_name_prefix="trans2vn-asr",
        )
        self.asr_semaphore = asyncio.Semaphore(self.max_asr_sessions)
        self._active_asr_slots = 0

    @property
    def active_asr_slots(self) -> int:
        return self._active_asr_slots

    async def run_nmt(self, fn, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.nmt_executor, lambda: fn(*args, **kwargs))

    async def run_asr(self, fn, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.asr_executor, lambda: fn(*args, **kwargs))

    async def try_acquire_asr_slot(self) -> bool:
        """Non-blocking Heavy Lane admission check backed by `asyncio.Semaphore`."""
        if self.max_asr_sessions <= 0 or self._active_asr_slots >= self.max_asr_sessions:
            return False
        self._active_asr_slots += 1
        await self.asr_semaphore.acquire()
        return True

    def release_asr_slot(self) -> None:
        if self._active_asr_slots > 0:
            self._active_asr_slots -= 1
            self.asr_semaphore.release()

    def shutdown(self, wait: bool = False) -> None:
        self.nmt_executor.shutdown(wait=wait, cancel_futures=True)
        self.asr_executor.shutdown(wait=wait, cancel_futures=True)


class ProtocolSessionHandler:
    """Transport-independent per-connection WebSocket protocol state machine."""

    def __init__(
        self,
        translator: TranslatorEngine,
        scheduler: BulkheadScheduler,
        config: ServerConfig,
        asr_backend: StreamingASRBackend | None = None,
        is_local_client: bool = False,
    ) -> None:
        self.translator = translator
        self.scheduler = scheduler
        self.config = config
        self.asr_backend = asr_backend
        self.is_local_client = is_local_client

        self.authenticated = False
        self.should_close = False
        self.active_sid: str | None = None
        self._holds_asr_slot = False
        self._asr_session: StreamingASRSession | None = None

    def _verify_token(self, token: str) -> bool:
        expected = self.config.auth_token
        if not expected:
            # Development/local mode: any non-empty token passes when server auth_token is unset
            return bool(token)
        return hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8"))

    async def handle_message(self, message: str | bytes) -> list[dict[str, Any]]:
        """Process one incoming WebSocket text or binary message and return response frames."""
        try:
            if isinstance(message, (bytes, bytearray, memoryview)):
                return await self._handle_binary(bytes(message))
            if isinstance(message, str):
                return await self._handle_text(message)
            raise ProtocolError(ERR_BAD_FRAME, "Unsupported WebSocket frame payload type")
        except ProtocolError as exc:
            if exc.code == ERR_UNAUTHORIZED:
                self.should_close = True
            return [build_error(exc.code, exc.msg, q=exc.q)]
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.exception("Unhandled error while processing WS message")
            return [build_error(ERR_INTERNAL, f"Internal server error: {type(exc).__name__}")]

    async def _handle_text(self, raw: str) -> list[dict[str, Any]]:
        frame = decode_json_frame(raw)
        msg_type = frame["t"]

        if not self.authenticated:
            if msg_type != "auth":
                self.should_close = True
                return [build_error(ERR_UNAUTHORIZED, "Authentication handshake required before sending frames")]
            token, _ver = validate_client_auth(frame)
            if not self._verify_token(token):
                self.should_close = True
                return [build_error(ERR_UNAUTHORIZED, "Invalid authentication token")]
            self.authenticated = True
            asr_ready = self.asr_backend is not None and self.scheduler.max_asr_sessions > 0
            lanes = ["nmt", "asr"] if asr_ready else ["nmt"]
            max_asr = self.scheduler.max_asr_sessions if asr_ready else 0
            return [build_auth_ok(lanes=lanes, max_asr=max_asr)]

        if msg_type == "p":
            ts = validate_ping(frame)
            return [build_pong(ts)]

        if msg_type == "ctx":
            sid, dom, reg, gl = validate_client_ctx(frame)
            self.translator.session_memory.upsert(sid=sid, dom=dom, reg=reg, gl=gl)
            self.active_sid = sid
            return [build_ctx_ack(sid=sid, ok=1)]

        if msg_type == "tr":
            q, lang_code, text, sid, spk = validate_client_tr(frame)
            eff_sid = sid or self.active_sid
            res = await self.scheduler.run_nmt(
                self.translator.translate_single,
                text,
                lang_code,
                eff_sid,
                spk,
            )
            return [
                build_translate_single_resp(
                    q=q,
                    lang_code=res.lang_code,
                    output=res.text,
                    ms=res.latency_ms,
                    cache_hit=res.cache_hit,
                )
            ]

        if msg_type == "b":
            q, lang_code, cues, sid = validate_client_batch(frame)
            eff_sid = sid or self.active_sid
            res = await self.scheduler.run_nmt(
                self.translator.translate_batch,
                cues,
                lang_code,
                eff_sid,
            )
            return [
                build_translate_batch_resp(
                    q=q,
                    lang_code=res.lang_code,
                    cues=res.cues,
                    ms=res.latency_ms,
                )
            ]

        if msg_type == "auth":
            asr_ready = self.asr_backend is not None and self.scheduler.max_asr_sessions > 0
            lanes = ["nmt", "asr"] if asr_ready else ["nmt"]
            max_asr = self.scheduler.max_asr_sessions if asr_ready else 0
            return [build_auth_ok(lanes=lanes, max_asr=max_asr)]

        raise ProtocolError(ERR_BAD_FRAME, f"Unsupported frame type: {msg_type!r}")

    async def _handle_binary(self, data: bytes) -> list[dict[str, Any]]:
        if not self.authenticated:
            self.should_close = True
            return [build_error(ERR_UNAUTHORIZED, "Authentication required before streaming audio")]

        frame = unpack_binary_frame(data)

        # Hard Invariant #4: PCM16 raw audio is allowed ONLY on local ws://127.0.0.1 sidecar
        if frame.msg_type == BINARY_PCM16_LOCAL and not (self.is_local_client or self.config.allow_remote_pcm16):
            return [
                build_error(
                    ERR_BAD_FRAME,
                    "Raw PCM16 audio is restricted to local ws://127.0.0.1; use Opus over Internet",
                    q=frame.seq_id,
                )
            ]

        # Reject binary audio cleanly if no real ASR model is configured on this server
        if self.asr_backend is None:
            return [
                build_error(
                    ERR_ASR_CAPACITY,
                    "Streaming ASR model not installed on server; enable video captions (CC)",
                    q=frame.seq_id,
                )
            ]

        # Heavy Lane admission control (Bulkhead isolation)
        if not self._holds_asr_slot:
            acquired = await self.scheduler.try_acquire_asr_slot()
            if not acquired:
                return [
                    build_error(
                        ERR_ASR_CAPACITY,
                        "Heavy Lane ASR capacity reached; failover to secondary endpoint",
                        q=frame.seq_id,
                    )
                ]
            self._holds_asr_slot = True
            self._asr_session = self.asr_backend.create_session(drm_silence_sec=self.config.drm_silence_sec)

        assert self._asr_session is not None
        asr_res = await self.scheduler.run_asr(
            self._asr_session.process_frame,
            frame.msg_type,
            frame.lang_flags,
            frame.seq_id,
            frame.payload,
        )

        if asr_res.drm_silence:
            return [
                build_error(
                    ERR_DRM_SILENCE,
                    "Sustained digital silence (>3s) detected; stream may be FairPlay/DRM protected",
                    q=frame.seq_id,
                )
            ]

        if not asr_res.text:
            return []

        # Translate ASR transcript on Fast Lane NMT (keeps session memory continuity)
        nmt_res = await self.scheduler.run_nmt(
            self.translator.translate_single,
            asr_res.text,
            asr_res.lang,
            self.active_sid,
        )
        return [
            build_audio_caption(
                q=frame.seq_id,
                is_final=asr_res.is_final,
                lang_code=nmt_res.lang_code,
                src_text=asr_res.text,
                vi_text=nmt_res.text,
                asr_ms=asr_res.asr_ms,
                nmt_ms=nmt_res.latency_ms,
            )
        ]

    async def close(self) -> None:
        """Release any Heavy Lane ASR slot and native stream resources."""
        if self._asr_session is not None:
            try:
                self._asr_session.close()
            finally:
                self._asr_session = None
        if self._holds_asr_slot:
            self._holds_asr_slot = False
            self.scheduler.release_asr_slot()


class Trans2VNWebSocketServer:
    """Production Zero-PyTorch async WebSocket server (`uvloop` + `websockets`, `compression=None`)."""

    def __init__(
        self,
        config: ServerConfig,
        translator: TranslatorEngine | None = None,
        asr_backend: StreamingASRBackend | None = None,
    ) -> None:
        self.config = config
        session_mem = SessionMemoryStore(
            max_sessions=config.max_sessions,
            ttl_sec=config.session_ttl_sec,
        )
        self.translator = (
            translator
            if translator is not None
            else TranslatorEngine(
                model_dirs=config.model_dirs,
                session_memory=session_mem,
                lru_cache_size=config.lru_cache_size,
                intra_threads=config.nmt_intra_threads,
                inter_threads=config.nmt_inter_threads,
            )
        )
        if asr_backend is not None:
            self.asr_backend: StreamingASRBackend | None = asr_backend
        else:
            self.asr_backend = self._try_load_sherpa_asr(config)

        effective_max_asr = config.max_asr_sessions if self.asr_backend is not None else 0
        self.scheduler = BulkheadScheduler(
            nmt_workers=config.nmt_workers,
            max_asr_sessions=effective_max_asr,
        )

    @staticmethod
    def _try_load_sherpa_asr(config: ServerConfig) -> StreamingASRBackend | None:
        """Auto-load real sherpa-onnx streaming ASR only if installed AND model files exist.

        Never silently falls back to StubStreamingASR in live runtime (prevents fabricating fake transcripts).
        """
        if not config.asr_model_dir or not SherpaOnnxASR.is_available():
            return None
        model_dir = Path(config.asr_model_dir)
        if not model_dir.exists():
            return None
        tokens = model_dir / "tokens.txt"
        encoders = sorted(model_dir.glob("*encoder*.onnx"))
        decoders = sorted(model_dir.glob("*decoder*.onnx"))
        joiners = sorted(model_dir.glob("*joiner*.onnx"))
        if not (tokens.exists() and encoders and decoders and joiners):
            return None
        try:
            return SherpaOnnxASR(
                tokens=str(tokens),
                encoder=str(encoders[0]),
                decoder=str(decoders[0]),
                joiner=str(joiners[0]),
                num_threads=config.asr_num_threads,
            )
        except Exception as exc:  # pragma: no cover - optional native runtime
            logger.warning("Failed to initialize sherpa-onnx ASR from %s: %s", model_dir, exc)
            return None

    @staticmethod
    def _is_local_peer(websocket: Any) -> bool:
        peer = getattr(websocket, "remote_address", None)
        if isinstance(peer, tuple) and peer:
            return str(peer[0]) in LOCAL_HOSTS
        return False

    async def _handle_connection(self, websocket: Any) -> None:
        handler = ProtocolSessionHandler(
            translator=self.translator,
            scheduler=self.scheduler,
            config=self.config,
            asr_backend=self.asr_backend,
            is_local_client=self._is_local_peer(websocket),
        )
        try:
            # First frame MUST be auth within `auth_timeout_sec`
            try:
                first_msg = await asyncio.wait_for(websocket.recv(), timeout=self.config.auth_timeout_sec)
            except asyncio.TimeoutError:
                await websocket.send(encode_json_frame(build_error(ERR_UNAUTHORIZED, "Auth handshake timeout")))
                await websocket.close(code=4001, reason="Auth timeout")
                return

            responses = await handler.handle_message(first_msg)
            for resp in responses:
                await websocket.send(encode_json_frame(resp))
            if handler.should_close:
                await websocket.close(code=4001, reason="Unauthorized")
                return

            async for msg in websocket:
                responses = await handler.handle_message(msg)
                for resp in responses:
                    await websocket.send(encode_json_frame(resp))
                if handler.should_close:
                    await websocket.close(code=4001, reason="Protocol close")
                    return
        finally:
            await handler.close()

    def _loaded_model_langs(self) -> list[str]:
        langs: list[str] = []
        for lang in ("en", "ja", "zh"):
            ct2 = getattr(self.translator, "_ct2_backend", None)
            onnx = getattr(self.translator, "_onnx_backend", None)
            if (ct2 is not None and ct2.has_model(lang)) or (onnx is not None and onnx.has_model(lang)):
                langs.append(lang)
        return langs

    def _process_http_request(self, connection: Any, request: Any) -> Any:
        """Respond to plain HTTP /health and / probes cleanly while letting WebSocket upgrades pass."""
        path = getattr(request, "path", "")
        headers = getattr(request, "headers", {})
        upgrade = str(headers.get("Upgrade", "")).lower() if hasattr(headers, "get") else ""
        if upgrade == "websocket":
            return None
        if path in ("/health", "/healthz", "/"):
            models = self._loaded_model_langs()
            asr_ready = self.asr_backend is not None and self.scheduler.max_asr_sessions > 0
            payload = json.dumps(
                {
                    "status": "ok",
                    "service": "trans2vn",
                    "ws_path": "/ws",
                    "models": models,
                    "backend": "ct2-int8" if models else "sample-fallback",
                    "asr_ready": asr_ready,
                    "lanes": ["nmt", "asr"] if asr_ready else ["nmt"],
                },
                separators=(",", ":"),
            )
            if hasattr(connection, "respond"):
                return connection.respond(http.HTTPStatus.OK, payload + "\n")
        return None

    async def serve(self, stop_event: asyncio.Event | None = None) -> None:
        import websockets  # type: ignore[import-not-found]

        # Hard Invariant #4: compression=None disables permessage-deflate completely!
        async with websockets.serve(
            self._handle_connection,
            self.config.host,
            self.config.port,
            compression=None,
            ping_interval=None,
            max_size=1_048_576,
            process_request=self._process_http_request,
        ):
            models = self._loaded_model_langs()
            logger.info(
                "Trans2VN WS server listening on ws://%s:%d (compression=None, max_asr=%d, heartbeat=%ds, models=%s)",
                self.config.host,
                self.config.port,
                self.config.max_asr_sessions,
                self.config.heartbeat_sec,
                models if models else ["sample-fallback"],
            )
            if stop_event is not None:
                await stop_event.wait()
            else:
                await asyncio.Future()

    def close(self) -> None:
        self.scheduler.shutdown(wait=False)


def _install_uvloop_if_available() -> bool:
    try:
        import uvloop  # type: ignore[import-not-found]

        uvloop.install()
        return True
    except ImportError:
        return False


def main(argv: list[str] | None = None) -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Trans2VN Zero-PyTorch WebSocket Server")
    parser.add_argument("--config", type=str, default="configs/serve_oracle_a1.yaml", help="YAML config path")
    parser.add_argument("--host", type=str, default=None, help="Bind host override")
    parser.add_argument("--port", type=int, default=None, help="Bind port override")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    using_uvloop = _install_uvloop_if_available()
    logger.info("Event loop: %s", "uvloop" if using_uvloop else "asyncio")

    cfg_path = Path(args.config)
    config = ServerConfig.from_yaml(cfg_path) if cfg_path.exists() else ServerConfig()
    if args.host:
        config.host = args.host
    if args.port:
        config.port = args.port

    server = Trans2VNWebSocketServer(config=config)
    try:
        asyncio.run(server.serve())
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":  # pragma: no cover
    main()
