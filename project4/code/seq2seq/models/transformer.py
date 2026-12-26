"""From-scratch Transformer Seq2Seq family (Vaswani Post-LN, Pre-LN+RMSNorm, RoPE+SwiGLU, KV-Cache).

Built entirely from basic PyTorch linear/norm operations without `nn.Transformer`
or `nn.MultiheadAttention` blackboxes, satisfying both core requirements and bonus explorations:
- `norm_type`: "layernorm" | "rmsnorm"
- `pre_norm`: False (Post-LN, Vaswani 2017) | True (Pre-LN, Xiong et al. 2020)
- `pos_type`: "sinusoidal" | "rope" (Rotary Position Embedding, Su et al. 2024)
- `ffn_type`: "relu" | "swiglu" (Shazeer 2020, parameter-matched 2/3 hidden scaling)
- Incremental `decode_step` with optional KV-Cache for latency benchmarking.
- Optional attention-weight export and `src_embeds_override` for causal perturbation audits.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from seq2seq.data import PAD_ID


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, NeurIPS 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


def build_norm(norm_type: str, dim: int) -> nn.Module:
    if norm_type == "layernorm":
        return nn.LayerNorm(dim)
    if norm_type == "rmsnorm":
        return RMSNorm(dim)
    raise ValueError(f"Unknown norm_type: {norm_type}")


class SinusoidalPositionalEncoding(nn.Module):
    """Deterministic sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, max_len, D]

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, offset : offset + seq_len, :]


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE, Su et al., 2024) applied to per-head Q and K."""

    def __init__(self, head_dim: int, max_len: int = 256, base: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [max_len, head_dim/2]
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def apply_rotary(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        # x: [B, H, T, D_h]
        seq_len = x.size(2)
        cos = self.cos_cached[:, :, offset : offset + seq_len, :]
        sin = self.sin_cached[:, :, offset : offset + seq_len, :]
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rot_even = x_even * cos - x_odd * sin
        rot_odd = x_even * sin + x_odd * cos
        out = torch.stack([rot_even, rot_odd], dim=-1).reshape(x.shape)
        return out


class MultiHeadAttention(nn.Module):
    """From-scratch Scaled Dot-Product Multi-Head Attention with RoPE and KV-Cache support."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        use_rope: bool = False,
        max_len: int = 256,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.rope = RotaryEmbedding(self.head_dim, max_len=max_len) if use_rope else None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_pad_mask: torch.Tensor | None = None,
        causal_mask: torch.Tensor | None = None,
        q_offset: int = 0,
        k_offset: int = 0,
        layer_cache: dict | None = None,
        cache_type: str | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, q_len, _ = query.shape

        q = (
            self.q_proj(query)
            .reshape(bsz, q_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        if self.rope is not None:
            q = self.rope.apply_rotary(q, offset=q_offset)

        if layer_cache is not None and cache_type == "cross" and "cross_k" in layer_cache:
            k = layer_cache["cross_k"]
            v = layer_cache["cross_v"]
        else:
            k_len = key.size(1)
            k = (
                self.k_proj(key)
                .reshape(bsz, k_len, self.n_heads, self.head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            v = (
                self.v_proj(value)
                .reshape(bsz, k_len, self.n_heads, self.head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            if self.rope is not None:
                k = self.rope.apply_rotary(k, offset=k_offset)

            if layer_cache is not None:
                if cache_type == "self":
                    if "self_k" in layer_cache:
                        k = torch.cat([layer_cache["self_k"], k], dim=2)
                        v = torch.cat([layer_cache["self_v"], v], dim=2)
                    layer_cache["self_k"] = k
                    layer_cache["self_v"] = v
                elif cache_type == "cross":
                    layer_cache["cross_k"] = k
                    layer_cache["cross_v"] = v

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, Q, K]

        if key_pad_mask is not None:
            # key_pad_mask: [B, K], True at <pad>
            scores = scores.masked_fill(key_pad_mask[:, None, None, :], -1e9)
        if causal_mask is not None:
            # causal_mask: [Q, K], True at future positions
            scores = scores.masked_fill(causal_mask[None, None, :, :], -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_dropped = self.attn_drop(attn_weights)
        context = torch.matmul(attn_dropped, v)  # [B, H, Q, D_h]
        context = context.transpose(1, 2).contiguous().reshape(bsz, q_len, self.d_model)
        out = self.o_proj(context)
        return out, (attn_weights if need_weights else None)


class PositionWiseFFN(nn.Module):
    """Standard ReLU FFN or parameter-matched SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        ffn_type: str = "relu",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ffn_type = ffn_type
        self.dropout = nn.Dropout(dropout)
        if ffn_type == "relu":
            self.w1 = nn.Linear(d_model, d_ff)
            self.w2 = nn.Linear(d_ff, d_model)
            self.hidden_dim = d_ff
        elif ffn_type == "swiglu":
            # Scale hidden size by 2/3 so 3*D*H_swiglu == 2*D*d_ff (iso-parameter!)
            h_swiglu = max(8, int(round((2.0 * d_ff) / 3.0)))
            self.w_gate = nn.Linear(d_model, h_swiglu, bias=False)
            self.w_up = nn.Linear(d_model, h_swiglu, bias=False)
            self.w_down = nn.Linear(h_swiglu, d_model, bias=False)
            self.hidden_dim = h_swiglu
        else:
            raise ValueError(f"Unsupported ffn_type: {ffn_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ffn_type == "relu":
            return self.w2(self.dropout(F.relu(self.w1(x))))
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.dropout(gated))


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        norm_type: str,
        pre_norm: bool,
        use_rope: bool,
    ):
        super().__init__()
        self.pre_norm = pre_norm
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=use_rope)
        self.ffn = PositionWiseFFN(d_model, d_ff, ffn_type="swiglu" if use_rope else "relu", dropout=dropout)
        self.norm1 = build_norm(norm_type, d_model)
        self.norm2 = build_norm(norm_type, d_model)
        self.drop = nn.Dropout(dropout)

    def set_ffn(self, ffn: PositionWiseFFN) -> None:
        self.ffn = ffn

    def forward(self, x: torch.Tensor, src_pad_mask: torch.Tensor) -> torch.Tensor:
        if self.pre_norm:
            attn_out, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), key_pad_mask=src_pad_mask)
            x = x + self.drop(attn_out)
            x = x + self.drop(self.ffn(self.norm2(x)))
            return x
        attn_out, _ = self.self_attn(x, x, x, key_pad_mask=src_pad_mask)
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        norm_type: str,
        pre_norm: bool,
        use_rope: bool,
        ffn_type: str,
    ):
        super().__init__()
        self.pre_norm = pre_norm
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=use_rope)
        # Cross-attention aligns two distinct sequences (DE -> EN); keep content-pure without RoPE phase bias
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=False)
        self.ffn = PositionWiseFFN(d_model, d_ff, ffn_type=ffn_type, dropout=dropout)
        self.norm1 = build_norm(norm_type, d_model)
        self.norm2 = build_norm(norm_type, d_model)
        self.norm3 = build_norm(norm_type, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        y: torch.Tensor,
        enc_out: torch.Tensor,
        src_pad_mask: torch.Tensor,
        trg_pad_mask: torch.Tensor | None,
        causal_mask: torch.Tensor | None,
        q_offset: int = 0,
        layer_cache: dict | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.pre_norm:
            y_norm = self.norm1(y)
            sa_out, _ = self.self_attn(
                y_norm,
                y_norm,
                y_norm,
                key_pad_mask=trg_pad_mask,
                causal_mask=causal_mask,
                q_offset=q_offset,
                k_offset=q_offset,
                layer_cache=layer_cache,
                cache_type="self" if layer_cache is not None else None,
            )
            y = y + self.drop(sa_out)

            y_norm2 = self.norm2(y)
            ca_out, cross_w = self.cross_attn(
                y_norm2,
                enc_out,
                enc_out,
                key_pad_mask=src_pad_mask,
                q_offset=q_offset,
                k_offset=0,
                layer_cache=layer_cache,
                cache_type="cross" if layer_cache is not None else None,
                need_weights=need_weights,
            )
            y = y + self.drop(ca_out)
            y = y + self.drop(self.ffn(self.norm3(y)))
            return y, cross_w

        sa_out, _ = self.self_attn(
            y,
            y,
            y,
            key_pad_mask=trg_pad_mask,
            causal_mask=causal_mask,
            q_offset=q_offset,
            k_offset=q_offset,
            layer_cache=layer_cache,
            cache_type="self" if layer_cache is not None else None,
        )
        y = self.norm1(y + self.drop(sa_out))
        ca_out, cross_w = self.cross_attn(
            y,
            enc_out,
            enc_out,
            key_pad_mask=src_pad_mask,
            q_offset=q_offset,
            k_offset=0,
            layer_cache=layer_cache,
            cache_type="cross" if layer_cache is not None else None,
            need_weights=need_weights,
        )
        y = self.norm2(y + self.drop(ca_out))
        y = self.norm3(y + self.drop(self.ffn(y)))
        return y, cross_w


class ScratchTransformerSeq2Seq(nn.Module):
    """Hand-built Encoder-Decoder Transformer with configurable modern architectural components."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 192,
        n_heads: int = 6,
        n_enc_layers: int = 3,
        n_dec_layers: int = 3,
        d_ff: int = 696,
        dropout: float = 0.1,
        norm_type: str = "layernorm",
        pre_norm: bool = False,
        pos_type: str = "sinusoidal",
        ffn_type: str = "relu",
        max_len: int = 256,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        if pos_type not in ("sinusoidal", "rope"):
            raise ValueError(f"Unknown pos_type: {pos_type}")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_enc_layers = n_enc_layers
        self.n_dec_layers = n_dec_layers
        self.d_ff = d_ff
        self.pre_norm = pre_norm
        self.pos_type = pos_type
        self.ffn_type = ffn_type
        self.emb_scale = math.sqrt(d_model)

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        use_rope = pos_type == "rope"
        self.pos_enc = None if use_rope else SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.emb_drop = nn.Dropout(dropout)

        self.encoder_layers = nn.ModuleList()
        for _ in range(n_enc_layers):
            lyr = TransformerEncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                norm_type=norm_type,
                pre_norm=pre_norm,
                use_rope=use_rope,
            )
            lyr.set_ffn(PositionWiseFFN(d_model, d_ff, ffn_type=ffn_type, dropout=dropout))
            self.encoder_layers.append(lyr)

        self.decoder_layers = nn.ModuleList(
            [
                TransformerDecoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    norm_type=norm_type,
                    pre_norm=pre_norm,
                    use_rope=use_rope,
                    ffn_type=ffn_type,
                )
                for _ in range(n_dec_layers)
            ]
        )

        self.enc_final_norm = build_norm(norm_type, d_model) if pre_norm else nn.Identity()
        self.dec_final_norm = build_norm(norm_type, d_model) if pre_norm else nn.Identity()

        self.output_head = nn.Linear(d_model, vocab_size)
        if tie_embeddings:
            self.output_head.weight = self.embedding.weight

        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=self.d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[PAD_ID].zero_()
        for name, param in self.named_parameters():
            if "embedding" in name or "output_head.weight" in name:
                continue
            if param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif "norm" not in name:
                nn.init.zeros_(param)

    @staticmethod
    def build_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular boolean mask (True = blocked future tokens)."""
        return torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)

    def embed_src(self, src_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(src_ids)

    def encode(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor | None = None,
        src_embeds_override: torch.Tensor | None = None,
    ) -> dict:
        src_pad_mask = src_ids.eq(PAD_ID)
        raw_emb = src_embeds_override if src_embeds_override is not None else self.embedding(src_ids)
        x = raw_emb * self.emb_scale
        if self.pos_enc is not None:
            x = self.pos_enc(x, offset=0)
        x = self.emb_drop(x)
        for layer in self.encoder_layers:
            x = layer(x, src_pad_mask=src_pad_mask)
        enc_out = self.enc_final_norm(x)
        return {
            "enc_out": enc_out,
            "src_pad_mask": src_pad_mask,
        }

    def decode_full(
        self,
        trg_in_ids: torch.Tensor,
        memory: dict,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Parallel causal decoding over prefix sequence trg_in_ids [B, T_q]."""
        trg_pad_mask = trg_in_ids.eq(PAD_ID)
        q_len = trg_in_ids.size(1)
        causal_mask = self.build_causal_mask(q_len, trg_in_ids.device)

        y = self.embedding(trg_in_ids) * self.emb_scale
        if self.pos_enc is not None:
            y = self.pos_enc(y, offset=0)
        y = self.emb_drop(y)

        last_cross_attn = None
        all_layer_attns = []
        for layer in self.decoder_layers:
            y, cross_w = layer(
                y,
                enc_out=memory["enc_out"],
                src_pad_mask=memory["src_pad_mask"],
                trg_pad_mask=trg_pad_mask,
                causal_mask=causal_mask,
                q_offset=0,
                layer_cache=None,
                need_weights=return_attn,
            )
            if return_attn and cross_w is not None:
                all_layer_attns.append(cross_w)
                last_cross_attn = cross_w

        y = self.dec_final_norm(y)
        logits = self.output_head(y)
        # Return stacked cross-attention [B, L_dec, H, T_q, S] when requested
        attn_tensor = torch.stack(all_layer_attns, dim=1) if (return_attn and all_layer_attns) else last_cross_attn
        return logits, attn_tensor

    def init_kv_cache(self) -> list[dict]:
        return [{} for _ in range(self.n_dec_layers)]

    def decode_step_cached(
        self,
        last_token: torch.Tensor,
        step_idx: int,
        memory: dict,
        kv_cache: list[dict],
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, list[dict], torch.Tensor | None]:
        """Incremental single-token decoding step with O(1) KV-Cache append."""
        tok_ids = last_token.unsqueeze(1)  # [B, 1]
        y = self.embedding(tok_ids) * self.emb_scale
        if self.pos_enc is not None:
            y = self.pos_enc(y, offset=step_idx)
        y = self.emb_drop(y)

        attns = []
        for lyr_idx, layer in enumerate(self.decoder_layers):
            y, cross_w = layer(
                y,
                enc_out=memory["enc_out"],
                src_pad_mask=memory["src_pad_mask"],
                trg_pad_mask=None,
                causal_mask=None,
                q_offset=step_idx,
                layer_cache=kv_cache[lyr_idx],
                need_weights=return_attn,
            )
            if return_attn and cross_w is not None:
                attns.append(cross_w.squeeze(2))  # [B, H, S]

        y = self.dec_final_norm(y)
        logits = self.output_head(y[:, 0, :])  # [B, V]
        attn_out = torch.stack(attns, dim=1) if (return_attn and attns) else None  # [B, L_dec, H, S]
        return logits, kv_cache, attn_out

    def forward(
        self,
        src_ids: torch.Tensor,
        trg_ids: torch.Tensor,
        src_lens: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 1.0,
        return_attn: bool = False,
        src_embeds_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        memory = self.encode(
            src_ids=src_ids,
            src_lens=src_lens,
            src_embeds_override=src_embeds_override,
        )
        return self.decode_full(trg_ids[:, :-1], memory=memory, return_attn=return_attn)
