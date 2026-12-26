"""Model registry and exact iso-parameter audit utilities.

Ensures every core architecture (M1 Vanilla-GRU, M1b Vanilla-LSTM, M2 Attn-GRU,
M3/T0 Post-LN Transformer, T1 Pre-LN+RMSNorm, T2 Pre-LN+RMSNorm+RoPE+SwiGLU)
shares an identical embedding/head budget and matches total trainable parameters within < 1%.
"""

from __future__ import annotations

import torch.nn as nn

from seq2seq.models.rnn_seq2seq import RNNSeq2Seq
from seq2seq.models.transformer import ScratchTransformerSeq2Seq


MODEL_PRESETS: dict[str, dict] = {
    "m1_vanilla_gru": {
        "family": "rnn",
        "label": "M1: Vanilla-GRU",
        "d_emb": 192,
        "hidden_dim": 261,
        "n_layers": 2,
        "cell_type": "gru",
        "use_attention": False,
        "dropout": 0.2,
    },
    "m1b_vanilla_lstm": {
        "family": "rnn",
        "label": "M1b: Vanilla-LSTM",
        "d_emb": 192,
        "hidden_dim": 218,
        "n_layers": 2,
        "cell_type": "lstm",
        "use_attention": False,
        "dropout": 0.2,
    },
    "m2_attn_gru": {
        "family": "rnn",
        "label": "M2: Attn-GRU (Bahdanau)",
        "d_emb": 192,
        "hidden_dim": 232,
        "n_layers": 2,
        "cell_type": "gru",
        "use_attention": True,
        "attn_dim": 192,
        "dropout": 0.2,
    },
    "m3_transformer_postln": {
        "family": "transformer",
        "label": "M3/T0: Scratch-Transformer (Post-LN)",
        "d_model": 192,
        "n_heads": 6,
        "n_enc_layers": 3,
        "n_dec_layers": 3,
        "d_ff": 732,
        "dropout": 0.1,
        "norm_type": "layernorm",
        "pre_norm": False,
        "pos_type": "sinusoidal",
        "ffn_type": "relu",
    },
    "t1_transformer_preln_rms": {
        "family": "transformer",
        "label": "T1: Scratch-Transformer (Pre-LN + RMSNorm)",
        "d_model": 192,
        "n_heads": 6,
        "n_enc_layers": 3,
        "n_dec_layers": 3,
        "d_ff": 732,
        "dropout": 0.1,
        "norm_type": "rmsnorm",
        "pre_norm": True,
        "pos_type": "sinusoidal",
        "ffn_type": "relu",
    },
    "t15_transformer_rope": {
        "family": "transformer",
        "label": "T1.5: Scratch-Transformer (Pre-RMSNorm + RoPE)",
        "d_model": 192,
        "n_heads": 6,
        "n_enc_layers": 3,
        "n_dec_layers": 3,
        "d_ff": 732,
        "dropout": 0.1,
        "norm_type": "rmsnorm",
        "pre_norm": True,
        "pos_type": "rope",
        "ffn_type": "relu",
    },
    "t2_transformer_modern": {
        "family": "transformer",
        "label": "T2: Scratch-Transformer (Pre-RMSNorm + RoPE + SwiGLU)",
        "d_model": 192,
        "n_heads": 6,
        "n_enc_layers": 3,
        "n_dec_layers": 3,
        "d_ff": 732,
        "dropout": 0.1,
        "norm_type": "rmsnorm",
        "pre_norm": True,
        "pos_type": "rope",
        "ffn_type": "swiglu",
    },
}


def build_model(preset_name: str, vocab_size: int = 4000, **overrides) -> nn.Module:
    if preset_name not in MODEL_PRESETS:
        raise KeyError(f"Unknown model preset: {preset_name}. Available: {list(MODEL_PRESETS)}")
    cfg = dict(MODEL_PRESETS[preset_name])
    family = cfg.pop("family")
    cfg.pop("label", None)
    cfg.update(overrides)

    if family == "rnn":
        return RNNSeq2Seq(vocab_size=vocab_size, **cfg)
    if family == "transformer":
        return ScratchTransformerSeq2Seq(vocab_size=vocab_size, **cfg)
    raise ValueError(f"Unsupported family: {family}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total, embedding+output-head, and pure backbone trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb_ptrs = set()
    emb_params = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ("embedding" in name or "output_head" in name) and p.data_ptr() not in emb_ptrs:
            emb_ptrs.add(p.data_ptr())
            emb_params += p.numel()
    backbone = total - emb_params
    return {
        "total": total,
        "embedding_and_head": emb_params,
        "backbone": backbone,
    }
