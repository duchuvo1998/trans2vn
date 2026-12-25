"""PC-friendly training utilities, hardware auto-detection, custom trainer, and Apache-2.0 Seq-KD."""

from .distill_teacher import (
    ALLOWED_TEACHERS,
    FORBIDDEN_MODEL_PATTERNS,
    LicenseViolationError,
    TeacherSpec,
    build_dialogue_distill_prompt,
    chunk_dialogue_turns,
    parse_teacher_dialogue_output,
    run_distillation,
    validate_teacher_model,
)
from .hardware import (
    AtomicCheckpointManager,
    DynamicTokenBatcher,
    HardwareProfile,
    NaNGuard,
    OSWakeLock,
    detect_hardware,
)
from .train_nmt import (
    TrainConfig,
    compute_chrf_pp,
    load_train_config,
    prepare_training_examples,
    run_training,
)

__all__ = [
    "ALLOWED_TEACHERS",
    "AtomicCheckpointManager",
    "DynamicTokenBatcher",
    "FORBIDDEN_MODEL_PATTERNS",
    "HardwareProfile",
    "LicenseViolationError",
    "NaNGuard",
    "OSWakeLock",
    "TeacherSpec",
    "TrainConfig",
    "build_dialogue_distill_prompt",
    "chunk_dialogue_turns",
    "compute_chrf_pp",
    "detect_hardware",
    "load_train_config",
    "parse_teacher_dialogue_output",
    "prepare_training_examples",
    "run_distillation",
    "run_training",
    "validate_teacher_model",
]
