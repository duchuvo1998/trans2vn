"""Pure NMT DESD Transformer model architecture and SentencePiece/Unigram tokenizer."""

from .desd_transformer import (
    TORCH_AVAILABLE,
    DESDConfig,
    DecodingConfig,
    apply_repetition_guard_scores,
    estimate_int8_size_mb,
    estimate_param_count,
)
from .tokenizer import (
    BOS_ID,
    BOS_TOKEN,
    CORE_SPECIAL_TOKENS,
    EOS_ID,
    EOS_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    SENTENCEPIECE_AVAILABLE,
    UNK_ID,
    UNK_TOKEN,
    SimpleSubwordTokenizer,
    TokenizerConfig,
    Trans2VNTokenizer,
    build_special_tokens,
    build_user_defined_symbols,
    train_tokenizer,
)

__all__ = [
    "BOS_ID",
    "BOS_TOKEN",
    "CORE_SPECIAL_TOKENS",
    "DESDConfig",
    "DecodingConfig",
    "EOS_ID",
    "EOS_TOKEN",
    "PAD_ID",
    "PAD_TOKEN",
    "SENTENCEPIECE_AVAILABLE",
    "SimpleSubwordTokenizer",
    "TORCH_AVAILABLE",
    "TokenizerConfig",
    "Trans2VNTokenizer",
    "UNK_ID",
    "UNK_TOKEN",
    "apply_repetition_guard_scores",
    "build_special_tokens",
    "build_user_defined_symbols",
    "estimate_int8_size_mb",
    "estimate_param_count",
    "train_tokenizer",
]

if TORCH_AVAILABLE:
    from .desd_transformer import (
        DecoderStepWrapper,
        DESDTransformer,
        EncoderWrapper,
    )

    __all__.extend(
        [
            "DESDTransformer",
            "DecoderStepWrapper",
            "EncoderWrapper",
        ]
    )
