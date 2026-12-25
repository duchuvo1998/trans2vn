"""PC-friendly training hardware auto-detection, OOM-proof batching, atomic checkpointing, and wake-lock.

Implements AGENTS.md #6 & plans/02-model-and-training.md §3:
- Auto hardware & precision:
    * CUDA cc >= 8.0 (RTX 30xx/40xx+) -> bf16
    * CUDA cc 7.5 (GTX 1660 / T4)     -> fp16 + NaN guard (auto fp32 fallback)
    * Apple MPS                       -> fp16, disable bitsandbytes, periodic empty_cache
    * CPU                             -> fp32
- DynamicTokenBatcher: packs batches by `max_tokens` (padded token budget) to prevent CUDA OOM.
- AtomicCheckpointManager: `.tmp -> flush + fsync -> os.replace` with `last_k=2` retention + `best`.
- OSWakeLock: cross-platform macOS / Windows / Linux sleep inhibitor context manager.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generic, Iterator, Sequence, TypeVar

T = TypeVar("T")

try:
    import torch as _torch  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    _torch = None


@dataclass(frozen=True)
class HardwareProfile:
    """Detected hardware & precision safety profile for local PC training."""

    device: str  # "cuda" | "mps" | "cpu"
    device_name: str
    precision: str  # "bf16" | "fp16" | "fp32"
    compute_capability: tuple[int, int] | None = None
    vram_gb: float | None = None
    use_grad_scaler: bool = False
    nan_guard: bool = False
    fallback_precision: str = "fp32"
    allow_bitsandbytes: bool = False
    periodic_empty_cache_steps: int = 0
    recommended_max_tokens: int = 2048
    recommended_grad_accum: int = 16

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "device_name": self.device_name,
            "precision": self.precision,
            "compute_capability": list(self.compute_capability) if self.compute_capability else None,
            "vram_gb": self.vram_gb,
            "use_grad_scaler": self.use_grad_scaler,
            "nan_guard": self.nan_guard,
            "fallback_precision": self.fallback_precision,
            "allow_bitsandbytes": self.allow_bitsandbytes,
            "periodic_empty_cache_steps": self.periodic_empty_cache_steps,
            "recommended_max_tokens": self.recommended_max_tokens,
            "recommended_grad_accum": self.recommended_grad_accum,
        }


def detect_hardware(
    override_device: str | None = None,
    override_precision: str | None = None,
    simulated_spec: dict[str, Any] | None = None,
) -> HardwareProfile:
    """Detect CUDA -> MPS -> CPU and pick safe precision & memory settings.

    `simulated_spec` allows unit tests to deterministically exercise all hardware paths
    (e.g. `{"device": "cuda", "compute_capability": (7, 5), "vram_gb": 6.0, "device_name": "GTX 1660"}`).
    """
    device = override_device.lower() if override_device else None
    device_name = "CPU"
    cc: tuple[int, int] | None = None
    vram_gb: float | None = None

    if simulated_spec is not None:
        device = str(simulated_spec.get("device", device or "cpu")).lower()
        device_name = str(simulated_spec.get("device_name", device.upper()))
        raw_cc = simulated_spec.get("compute_capability")
        cc = (int(raw_cc[0]), int(raw_cc[1])) if raw_cc is not None else None
        raw_vram = simulated_spec.get("vram_gb")
        vram_gb = float(raw_vram) if raw_vram is not None else None
    else:
        if device is None:
            if _torch is not None and _torch.cuda.is_available():
                device = "cuda"
            elif (
                _torch is not None
                and hasattr(_torch.backends, "mps")
                and _torch.backends.mps.is_available()
            ):
                device = "mps"
            else:
                device = "cpu"

        if device == "cuda" and _torch is not None and _torch.cuda.is_available():
            props = _torch.cuda.get_device_properties(0)
            device_name = str(props.name)
            cc = (int(props.major), int(props.minor))
            vram_gb = round(float(props.total_memory) / (1024**3), 2)
        elif device == "mps":
            device_name = "Apple Silicon MPS"
        else:
            device = "cpu"
            device_name = f"CPU ({os.cpu_count() or 1} threads)"

    # Select safe precision & guards per hardware class
    if device == "cuda":
        if cc is not None and cc >= (8, 0):
            precision = "bf16"
            use_grad_scaler = False
            nan_guard = False
            allow_bnb = True
        elif cc is not None and cc >= (7, 5):
            # Turing / GTX 1660 / T4: fp16 with NaN guard and automatic fp32 fallback
            precision = "fp16"
            use_grad_scaler = True
            nan_guard = True
            allow_bnb = True
        else:
            precision = "fp32"
            use_grad_scaler = False
            nan_guard = True
            allow_bnb = False

        if vram_gb is not None and vram_gb <= 6.5:
            max_tokens = 1536
            grad_accum = 24
            empty_cache_steps = 100
        elif vram_gb is not None and vram_gb <= 10.0:
            max_tokens = 2048
            grad_accum = 16
            empty_cache_steps = 200
        else:
            max_tokens = 3072
            grad_accum = 8
            empty_cache_steps = 0
    elif device == "mps":
        precision = "fp16"
        use_grad_scaler = False
        nan_guard = True
        allow_bnb = False  # bitsandbytes is unsupported on Apple MPS
        empty_cache_steps = 50
        max_tokens = 2048
        grad_accum = 16
    else:
        precision = "fp32"
        use_grad_scaler = False
        nan_guard = False
        allow_bnb = False
        empty_cache_steps = 0
        max_tokens = 1024
        grad_accum = 8

    if override_precision:
        precision = override_precision.lower()
        use_grad_scaler = device == "cuda" and precision == "fp16"

    return HardwareProfile(
        device=device,
        device_name=device_name,
        precision=precision,
        compute_capability=cc,
        vram_gb=vram_gb,
        use_grad_scaler=use_grad_scaler,
        nan_guard=nan_guard,
        fallback_precision="fp32",
        allow_bitsandbytes=allow_bnb,
        periodic_empty_cache_steps=empty_cache_steps,
        recommended_max_tokens=max_tokens,
        recommended_grad_accum=grad_accum,
    )


def maybe_empty_device_cache(profile: HardwareProfile, step: int) -> bool:
    """Periodically release allocator cache on MPS / low-VRAM CUDA."""
    if profile.periodic_empty_cache_steps <= 0 or step <= 0:
        return False
    if step % profile.periodic_empty_cache_steps != 0:
        return False
    if _torch is None:
        return False
    if profile.device == "mps" and hasattr(_torch, "mps") and hasattr(_torch.mps, "empty_cache"):
        _torch.mps.empty_cache()
        return True
    if profile.device == "cuda" and _torch.cuda.is_available():
        _torch.cuda.empty_cache()
        return True
    return False


class NaNGuard:
    """Monitors fp16 loss stability (e.g. GTX 1660) and triggers automatic fallback to fp32."""

    def __init__(self, initial_precision: str, max_consecutive_nans: int = 3) -> None:
        self.active_precision = initial_precision
        self.max_consecutive_nans = max(1, max_consecutive_nans)
        self.consecutive_nans = 0
        self.total_nans = 0
        self.fell_back_to_fp32 = False

    def check_loss(self, loss_value: float) -> bool:
        """Return True if loss is finite; False if NaN/Inf (updating fallback state)."""
        if math.isfinite(loss_value):
            self.consecutive_nans = 0
            return True
        self.consecutive_nans += 1
        self.total_nans += 1
        if self.consecutive_nans >= self.max_consecutive_nans and self.active_precision != "fp32":
            self.active_precision = "fp32"
            self.fell_back_to_fp32 = True
            self.consecutive_nans = 0
        return False


class DynamicTokenBatcher(Generic[T]):
    """OOM-proof batcher packing samples so padded batch tokens NEVER exceed `max_tokens`.

    Padded token cost of a batch B is:
        len(B) * (max(src_len for s in B) + max(tgt_len for s in B))
    Guarantees both padded and unpadded token counts stay <= `max_tokens`.
    """

    def __init__(
        self,
        items: Sequence[T],
        length_fn: Callable[[T], tuple[int, int]],
        max_tokens: int = 2048,
        max_sentences: int = 128,
        bucket_size: int = 512,
        shuffle: bool = True,
        drop_oversize: bool = True,
        seed: int = 42,
    ) -> None:
        if max_tokens < 2:
            raise ValueError("max_tokens must be >= 2")
        self.items = list(items)
        self.length_fn = length_fn
        self.max_tokens = int(max_tokens)
        self.max_sentences = max(1, int(max_sentences))
        self.bucket_size = max(1, int(bucket_size))
        self.shuffle = shuffle
        self.drop_oversize = drop_oversize
        self.seed = seed

    def build_batches(self, epoch: int = 0) -> list[list[T]]:
        rng = random.Random(self.seed + epoch)
        indexed: list[tuple[T, int, int]] = []
        for item in self.items:
            sl, tl = self.length_fn(item)
            sl = max(1, int(sl))
            tl = max(1, int(tl))
            if sl + tl > self.max_tokens:
                if self.drop_oversize:
                    continue
            indexed.append((item, sl, tl))

        if self.shuffle:
            rng.shuffle(indexed)

        batches: list[list[T]] = []
        # Sort within mega-buckets to minimize padding waste while preserving stochasticity
        for start in range(0, len(indexed), self.bucket_size):
            bucket = indexed[start : start + self.bucket_size]
            bucket.sort(key=lambda x: (x[1] + x[2], x[1]))

            cur_batch: list[T] = []
            cur_max_src = 0
            cur_max_tgt = 0

            for item, sl, tl in bucket:
                new_max_src = max(cur_max_src, sl)
                new_max_tgt = max(cur_max_tgt, tl)
                new_count = len(cur_batch) + 1
                padded_tokens = new_count * (new_max_src + new_max_tgt)

                if cur_batch and (padded_tokens > self.max_tokens or new_count > self.max_sentences):
                    batches.append(cur_batch)
                    cur_batch = [item]
                    cur_max_src = sl
                    cur_max_tgt = tl
                else:
                    cur_batch.append(item)
                    cur_max_src = new_max_src
                    cur_max_tgt = new_max_tgt

            if cur_batch:
                batches.append(cur_batch)

        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def iter_batches(self, epoch: int = 0, start_batch_idx: int = 0) -> Iterator[tuple[int, list[T]]]:
        batches = self.build_batches(epoch=epoch)
        for idx in range(start_batch_idx, len(batches)):
            yield idx, batches[idx]


def _atomic_write_bytes(target: Path, data: bytes) -> Path:
    """Write bytes atomically via `.tmp -> flush + fsync -> os.replace`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with tmp_path.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


class AtomicCheckpointManager:
    """Crash-safe atomic checkpoint manager (`.tmp -> fsync -> os.replace`) with `last_k` pruning.

    Persists full auto-resume state:
    `step`, `epoch`, `dataloader_pos`, `best_metric`, `rng_state`, `model_state`, `optimizer_state`.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        last_k: int = 2,
        serialization: str = "auto",  # "auto" | "torch" | "pickle" | "json"
    ) -> None:
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.last_k = max(1, int(last_k))
        if serialization == "auto":
            self.serialization = "torch" if _torch is not None else "pickle"
        else:
            self.serialization = serialization
        self._ext = ".pt" if self.serialization == "torch" else (".json" if self.serialization == "json" else ".pkl")

    def _serialize_atomic(self, target: Path, payload: dict[str, Any]) -> Path:
        if self.serialization == "json":
            raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            return _atomic_write_bytes(target, raw)
        if self.serialization == "pickle":
            raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
            return _atomic_write_bytes(target, raw)
        if self.serialization == "torch":
            if _torch is None:
                raise RuntimeError("torch serialization requested but PyTorch is not installed.")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}")
            try:
                with tmp_path.open("wb") as f:
                    _torch.save(payload, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, target)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            return target
        raise ValueError(f"Unsupported serialization format: {self.serialization!r}")

    def _deserialize(self, path: Path) -> dict[str, Any]:
        if path.suffix == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        if path.suffix == ".pt":
            if _torch is None:
                raise RuntimeError("Cannot load .pt checkpoint without PyTorch installed.")
            return _torch.load(path, map_location="cpu", weights_only=False)
        with path.open("rb") as f:
            return pickle.load(f)

    def list_step_checkpoints(self) -> list[Path]:
        """Return step checkpoints sorted ascending by step number."""
        found: list[tuple[int, Path]] = []
        for p in self.dir.glob(f"step_*{self._ext}"):
            stem = p.stem
            try:
                step_num = int(stem.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            found.append((step_num, p))
        found.sort(key=lambda x: x[0])
        return [p for _, p in found]

    def save(
        self,
        step: int,
        state: dict[str, Any],
        metric: float | None = None,
        is_best: bool = False,
    ) -> Path:
        """Atomically persist step checkpoint, update `latest.json`, optionally save `best`, and prune to `last_k`."""
        payload = dict(state)
        payload.setdefault("step", int(step))
        if metric is not None:
            payload["metric"] = float(metric)
        payload["saved_at"] = time.time()

        step_path = self.dir / f"step_{step:08d}{self._ext}"
        self._serialize_atomic(step_path, payload)

        best_path = self.dir / f"best{self._ext}"
        if is_best:
            self._serialize_atomic(best_path, payload)

        # Update latest.json atomically
        meta = {
            "latest_step": int(step),
            "latest_file": step_path.name,
            "best_file": best_path.name if best_path.exists() else None,
            "metric": float(metric) if metric is not None else payload.get("metric"),
            "serialization": self.serialization,
        }
        _atomic_write_bytes(
            self.dir / "latest.json",
            json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"),
        )

        # Prune older step checkpoints keeping only `last_k`
        existing = self.list_step_checkpoints()
        if len(existing) > self.last_k:
            for old_path in existing[: len(existing) - self.last_k]:
                old_path.unlink(missing_ok=True)

        return step_path

    def load_latest(self) -> dict[str, Any] | None:
        meta_path = self.dir / "latest.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            latest_file = meta.get("latest_file")
            if latest_file:
                cand = self.dir / latest_file
                if cand.exists():
                    return self._deserialize(cand)
        existing = self.list_step_checkpoints()
        if existing:
            return self._deserialize(existing[-1])
        return None

    def load_best(self) -> dict[str, Any] | None:
        for ext in (self._ext, ".pt", ".pkl", ".json"):
            cand = self.dir / f"best{ext}"
            if cand.exists():
                return self._deserialize(cand)
        return None

    def load_path(self, path: str | Path) -> dict[str, Any]:
        return self._deserialize(Path(path))


class OSWakeLock:
    """Cross-platform wake-lock context manager to stop PCs from sleeping mid-training."""

    def __init__(self, reason: str = "trans2vn NMT training", enabled: bool = True) -> None:
        self.reason = reason
        self.enabled = enabled
        self.active = False
        self.backend = "noop"
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> OSWakeLock:
        if not self.enabled:
            self.backend = "disabled"
            return self

        platform = sys.platform
        try:
            if platform == "darwin" and shutil.which("caffeinate"):
                self._proc = subprocess.Popen(
                    ["caffeinate", "-i", "-w", str(os.getpid())],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.active = True
                self.backend = "darwin:caffeinate"
            elif platform == "win32":  # pragma: no cover - Windows only
                import ctypes

                es_continuous = 0x80000000
                es_system_required = 0x00000001
                ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
                self.active = True
                self.backend = "win32:SetThreadExecutionState"
            elif platform.startswith("linux") and shutil.which("systemd-inhibit"):
                # Only use systemd-inhibit when D-Bus session/system bus is actually reachable
                if os.path.exists("/run/dbus/system_bus_socket"):
                    self._proc = subprocess.Popen(
                        [
                            "systemd-inhibit",
                            "--what=idle:sleep",
                            "--who=trans2vn",
                            f"--why={self.reason}",
                            "tail",
                            "-f",
                            "/dev/null",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    self.active = True
                    self.backend = "linux:systemd-inhibit"
                else:
                    self.backend = "linux:noop-container"
            else:
                self.backend = f"{platform}:noop"
        except Exception:
            self.active = False
            self.backend = f"{platform}:noop-error"
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        elif self.backend == "win32:SetThreadExecutionState":  # pragma: no cover
            try:
                import ctypes

                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass
        self.active = False
