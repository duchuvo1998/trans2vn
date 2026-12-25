#!/usr/bin/env python3
"""Lightweight Zero-PyTorch Local Sidecar launcher for Trans2VN Desktop Clients.

Starts the local WebSocket translation/ASR sidecar strictly bound to loopback
(`ws://127.0.0.1:8765`) so macOS ScreenCaptureKit and Windows WASAPI Process
Loopback clients can stream raw PCM16 (`msg_type=0x03`) with zero network latency
and zero VPS bandwidth usage.

Hard Invariants enforced by this launcher:
- ZERO PyTorch / Transformers / FastAPI imports allowed at runtime.
- Loopback-only bind (`127.0.0.1` / `localhost` / `::1`) by default.
- Disables `permessage-deflate` and enforces 25s heartbeat contract.
- Writes discovery metadata (including ephemeral local token) to
  `~/.trans2vn/sidecar.json` with restrictive `0600` file permissions.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.util
import json
import logging
import os
import secrets
import signal
import sys
import time
from pathlib import Path
from typing import Any

FORBIDDEN_RUNTIME_MODULES = ("torch", "transformers", "fastapi")
ALLOWED_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_RUNTIME_DIR = Path.home() / ".trans2vn"


def _ensure_repo_src_on_path() -> None:
    """Adds `<repo>/src` to `sys.path` when launched directly from the repo tree."""
    repo_root = Path(__file__).resolve().parents[2]
    src_dir = repo_root / "src"
    if src_dir.is_dir():
        src_str = str(src_dir)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)


def assert_zero_pytorch_runtime() -> None:
    """Verifies no forbidden heavy ML/web frameworks are loaded in memory."""
    loaded = [mod for mod in FORBIDDEN_RUNTIME_MODULES if mod in sys.modules]
    if loaded:
        raise RuntimeError(
            f"Hard Invariant violated: forbidden runtime modules loaded: {', '.join(loaded)}"
        )


def _install_uvloop_if_available() -> bool:
    """Enables `uvloop` on POSIX platforms when installed."""
    if sys.platform == "win32":
        return False
    try:
        uvloop = importlib.import_module("uvloop")
        uvloop.install()
        return True
    except ImportError:
        return False


def _write_secure_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically writes a JSON file with owner-only permissions (0600 on POSIX)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    if os.name == "posix":
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, raw.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
    else:
        tmp_path.write_text(raw, encoding="utf-8")

    os.replace(tmp_path, path)


def _cleanup_runtime_files(manifest_path: Path, pid_path: Path) -> None:
    for p in (manifest_path, pid_path):
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


def _load_ws_server_module() -> tuple[str, Any] | None:
    """Locates the Zero-PyTorch `trans2vn.serve.ws_server` module."""
    _ensure_repo_src_on_path()
    try:
        mod = importlib.import_module("trans2vn.serve.ws_server")
    except ImportError:
        return None
    if hasattr(mod, "Trans2VNWebSocketServer") and hasattr(mod, "ServerConfig"):
        assert_zero_pytorch_runtime()
        return "trans2vn.serve.ws_server.Trans2VNWebSocketServer", mod
    return None


def _build_env_summary(args: argparse.Namespace, token: str) -> dict[str, Any]:
    url = f"ws://{args.host}:{args.port}"
    return {
        "id": "local-sidecar",
        "url": url,
        "host": args.host,
        "port": args.port,
        "pid": os.getpid(),
        "startedAt": int(time.time()),
        "lanes": ["nmt", "asr"] if args.max_asr > 0 else ["nmt"],
        "maxAsr": args.max_asr,
        "audioCodecs": ["pcm16", "opus"],
        "permessageDeflate": False,
        "heartbeatSec": 25,
        "token": token,
    }


def _configure_environment(args: argparse.Namespace, token: str) -> None:
    """Propagates sidecar configuration via standard `TRANS2VN_*` env variables."""
    os.environ["TRANS2VN_HOST"] = args.host
    os.environ["TRANS2VN_PORT"] = str(args.port)
    os.environ["TRANS2VN_AUTH_TOKEN"] = token
    os.environ["TRANS2VN_TOKEN"] = token
    os.environ["TRANS2VN_MAX_ASR_SESSIONS"] = str(args.max_asr)
    os.environ["TRANS2VN_MAX_ASR"] = str(args.max_asr)
    os.environ["TRANS2VN_ALLOW_PCM16_LOCAL"] = "1"
    os.environ["TRANS2VN_PERMESSAGE_DEFLATE"] = "0"
    if args.config:
        os.environ["TRANS2VN_CONFIG"] = str(args.config)


def run_self_check(args: argparse.Namespace) -> int:
    """Runs offline diagnostics without binding a network socket."""
    assert_zero_pytorch_runtime()
    if args.host not in ALLOWED_LOOPBACK_HOSTS and not args.allow_non_loopback:
        print(
            f"[ERROR] Refusing non-loopback host '{args.host}' "
            "(pass --allow-non-loopback to override).",
            file=sys.stderr,
        )
        return 2

    uvloop_ok = _install_uvloop_if_available()
    server_info = _load_ws_server_module()
    websockets_ok = importlib.util.find_spec("websockets") is not None
    ct2_ok = importlib.util.find_spec("ctranslate2") is not None
    sherpa_ok = importlib.util.find_spec("sherpa_onnx") is not None
    assert_zero_pytorch_runtime()

    report = {
        "status": "ok",
        "endpoint": f"ws://{args.host}:{args.port}",
        "loopbackOnly": args.host in ALLOWED_LOOPBACK_HOSTS,
        "zeroPyTorchVerified": True,
        "uvloopAvailable": uvloop_ok,
        "websocketsInstalled": websockets_ok,
        "ctranslate2Installed": ct2_ok,
        "sherpaOnnxInstalled": sherpa_ok,
        "serveEntrypoint": server_info[0] if server_info else None,
        "permessageDeflate": False,
        "heartbeatSec": 25,
    }
    print(json.dumps(report, indent=2))
    return 0


def launch_sidecar(args: argparse.Namespace) -> int:
    """Boots the local Zero-PyTorch WebSocket sidecar server."""
    if args.host not in ALLOWED_LOOPBACK_HOSTS and not args.allow_non_loopback:
        print(
            f"[ERROR] Local Sidecar must bind to loopback ({', '.join(sorted(ALLOWED_LOOPBACK_HOSTS))}) "
            "because PCM16 raw audio (0x03) is local-only. Use --allow-non-loopback only behind TLS.",
            file=sys.stderr,
        )
        return 2

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [trans2vn-sidecar] %(levelname)s %(message)s",
    )
    logger = logging.getLogger("trans2vn.sidecar")

    uvloop_enabled = _install_uvloop_if_available()
    token = (
        os.environ.get("TRANS2VN_AUTH_TOKEN")
        or os.environ.get("TRANS2VN_TOKEN")
        or secrets.token_urlsafe(24)
    )
    _configure_environment(args, token)

    runtime_dir = Path(args.runtime_dir).expanduser()
    manifest_path = runtime_dir / "sidecar.json"
    pid_path = runtime_dir / "sidecar.pid"

    server_info = _load_ws_server_module()
    if server_info is None:
        logger.error(
            "Không tìm thấy module serving `trans2vn.serve.ws_server`. "
            "Hãy đảm bảo Phase 1 (`src/trans2vn/serve/`) đã sẵn sàng và cài `pip install -e '.[serve]'`."
        )
        return 1

    entrypoint_name, ws_mod = server_info
    ServerConfig = ws_mod.ServerConfig
    Trans2VNWebSocketServer = ws_mod.Trans2VNWebSocketServer

    if args.config and Path(args.config).exists():
        config = ServerConfig.from_yaml(args.config)
    else:
        config = ServerConfig()

    config.host = args.host
    config.port = args.port
    config.auth_token = token
    config.max_asr_sessions = args.max_asr
    config.permessage_deflate = False
    config.heartbeat_sec = 25
    config.allow_remote_pcm16 = False

    manifest = _build_env_summary(args, token)
    _write_secure_json(manifest_path, manifest)
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")

    logger.info(
        "Starting Trans2VN Local Sidecar at ws://%s:%d (entrypoint=%s, uvloop=%s, max_asr=%d)",
        args.host,
        args.port,
        entrypoint_name,
        uvloop_enabled,
        args.max_asr,
    )
    logger.info("Sidecar discovery manifest written to %s (mode 0600)", manifest_path)

    server = Trans2VNWebSocketServer(config=config)

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d — shutting down Local Sidecar cleanly...", signum)
        _cleanup_runtime_files(manifest_path, pid_path)
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        assert_zero_pytorch_runtime()
        asyncio.run(server.serve())
    except (SystemExit, KeyboardInterrupt):
        return 0
    finally:
        server.close()
        _cleanup_runtime_files(manifest_path, pid_path)

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sidecar_launcher.py",
        description="Launch Trans2VN Zero-PyTorch Local Sidecar (ws://127.0.0.1:8765) for Desktop clients.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("TRANS2VN_HOST", DEFAULT_HOST),
        help=f"Bind address (default: {DEFAULT_HOST}; loopback enforced).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("TRANS2VN_PORT", str(DEFAULT_PORT))),
        help=f"WebSocket port (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("TRANS2VN_CONFIG"),
        help="Optional path to serve YAML config (e.g. configs/serve_pc.yaml).",
    )
    parser.add_argument(
        "--max-asr",
        type=int,
        default=int(os.environ.get("TRANS2VN_MAX_ASR", "4")),
        help="Maximum concurrent Heavy Lane ASR sessions (default: 4).",
    )
    parser.add_argument(
        "--runtime-dir",
        default=str(DEFAULT_RUNTIME_DIR),
        help="Directory for sidecar.json & sidecar.pid (default: ~/.trans2vn).",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("TRANS2VN_LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    parser.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="Allow binding outside loopback (NOT recommended without TLS reverse proxy).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify Zero-PyTorch invariant & runtime dependencies without starting server.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check:
        return run_self_check(args)
    return launch_sidecar(args)


if __name__ == "__main__":
    raise SystemExit(main())
