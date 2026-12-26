"""Hand-crafted RNN Seq2Seq family (Vanilla GRU/LSTM bottleneck & Bahdanau Attention RNN).

Designed for strict iso-parameter comparison against from-scratch Transformer:
- Shares the exact same 3-way tied embedding & output projection head (`vocab_size x d_emb`).
- Supports `cell_type` in {"gru", "lstm"} and `use_attention` in {False, True}.
- Supports Teacher Forcing / Scheduled Sampling during training.
- Exposes incremental `encode` / `decode_step` for Greedy & Beam Search decoding,
  attention matrix extraction, and `src_embeds_override` for gradient & perturbation diagnostics.
"""

from __future__ import annotations

import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from seq2seq.data import PAD_ID


class BahdanauAttention(nn.Module):
    """Additive attention: e_{t,j} = v^T tanh(W_s s_{t-1} + W_h h_j)."""

    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int):
        super().__init__()
        self.w_enc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.w_dec = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        dec_state: torch.Tensor,
        enc_outputs: torch.Tensor,
        enc_proj: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            dec_state: [B, H_dec] top-layer decoder state s_{t-1}
            enc_outputs: [B, S, 2*H_enc]
            enc_proj: [B, S, A] precomputed W_h h_j
            src_pad_mask: [B, S] bool tensor, True where token is <pad>
        Returns:
            context: [B, 2*H_enc]
            attn_weights: [B, S]
        """
        dec_proj = self.w_dec(dec_state).unsqueeze(1)  # [B, 1, A]
        energy = self.v(torch.tanh(enc_proj + dec_proj)).squeeze(-1)  # [B, S]
        energy = energy.masked_fill(src_pad_mask, -1e9)
        attn_weights = F.softmax(energy, dim=-1)  # [B, S]
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)  # [B, 2*H_enc]
        return context, attn_weights


class RNNSeq2Seq(nn.Module):
    """Modular Encoder-Decoder RNN supporting GRU/LSTM with or without Bahdanau Attention."""

    def __init__(
        self,
        vocab_size: int,
        d_emb: int = 192,
        hidden_dim: int = 261,
        n_layers: int = 2,
        cell_type: str = "gru",
        use_attention: bool = False,
        attn_dim: int = 192,
        dropout: float = 0.2,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        if cell_type not in ("gru", "lstm"):
            raise ValueError(f"Unsupported cell_type: {cell_type}")
        self.vocab_size = vocab_size
        self.d_emb = d_emb
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.cell_type = cell_type
        self.use_attention = use_attention
        self.dropout = nn.Dropout(dropout)

        # Shared token embedding and weight-tied output head
        self.embedding = nn.Embedding(vocab_size, d_emb, padding_idx=PAD_ID)
        rnn_cls = nn.GRU if cell_type == "gru" else nn.LSTM

        self.encoder = rnn_cls(
            input_size=d_emb,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        # Bridge bidirectional encoder final states [2*H] -> decoder initial states [H] per layer
        self.bridge_h = nn.ModuleList(
            [nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(n_layers)]
        )
        if cell_type == "lstm":
            self.bridge_c = nn.ModuleList(
                [nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(n_layers)]
            )
        else:
            self.bridge_c = None

        dec_input_dim = d_emb + (2 * hidden_dim if use_attention else 0)
        self.decoder = rnn_cls(
            input_size=dec_input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=False,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        if use_attention:
            self.attention = BahdanauAttention(
                enc_dim=2 * hidden_dim,
                dec_dim=hidden_dim,
                attn_dim=attn_dim,
            )
            out_in_dim = hidden_dim + 2 * hidden_dim + d_emb
        else:
            self.attention = None
            out_in_dim = hidden_dim

        self.pre_output = nn.Linear(out_in_dim, d_emb)
        self.output_head = nn.Linear(d_emb, vocab_size)
        if tie_embeddings:
            self.output_head.weight = self.embedding.weight

        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=self.d_emb ** -0.5)
        with torch.no_grad():
            self.embedding.weight[PAD_ID].zero_()
        for name, param in self.named_parameters():
            if "embedding" in name or "output_head.weight" in name:
                continue
            if param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            else:
                nn.init.zeros_(param)

    def embed_src(self, src_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(src_ids)

    def encode(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor | None = None,
        src_embeds_override: torch.Tensor | None = None,
    ) -> dict:
        """Encode source sequence and prepare initial decoder state."""
        src_pad_mask = src_ids.eq(PAD_ID)  # [B, S]
        raw_emb = src_embeds_override if src_embeds_override is not None else self.embedding(src_ids)
        emb = self.dropout(raw_emb)
        bsz, max_s, _ = emb.shape

        if src_lens is not None:
            lengths_cpu = src_lens.detach().to("cpu", dtype=torch.int64).clamp(min=1)
            packed = pack_padded_sequence(emb, lengths_cpu, batch_first=True, enforce_sorted=False)
            packed_out, hidden = self.encoder(packed)
            enc_outputs, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=max_s
            )
            enc_outputs = enc_outputs.contiguous()
        else:
            enc_outputs, hidden = self.encoder(emb)
            enc_outputs = enc_outputs.contiguous()

        if self.cell_type == "gru":
            # hidden: [2*n_layers, B, H]
            h_layers = []
            for lyr in range(self.n_layers):
                h_cat = torch.cat([hidden[2 * lyr], hidden[2 * lyr + 1]], dim=-1)
                h_layers.append(torch.tanh(self.bridge_h[lyr](h_cat)))
            dec_state = torch.stack(h_layers, dim=0).contiguous()
        else:
            h_n, c_n = hidden
            h_layers, c_layers = [], []
            for lyr in range(self.n_layers):
                h_cat = torch.cat([h_n[2 * lyr], h_n[2 * lyr + 1]], dim=-1)
                c_cat = torch.cat([c_n[2 * lyr], c_n[2 * lyr + 1]], dim=-1)
                h_layers.append(torch.tanh(self.bridge_h[lyr](h_cat)))
                c_layers.append(torch.tanh(self.bridge_c[lyr](c_cat)))
            dec_state = (
                torch.stack(h_layers, dim=0).contiguous(),
                torch.stack(c_layers, dim=0).contiguous(),
            )

        enc_proj = self.attention.w_enc(enc_outputs) if self.use_attention else None
        return {
            "enc_outputs": enc_outputs,
            "enc_proj": enc_proj,
            "dec_state": dec_state,
            "src_pad_mask": src_pad_mask,
        }

    def _top_hidden(self, dec_state: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        if self.cell_type == "gru":
            return dec_state[-1]
        return dec_state[0][-1]

    def decode_step(
        self,
        prev_tokens: torch.Tensor,
        dec_state: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        memory: dict,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        """Run a single autoregressive decoding step.

        Args:
            prev_tokens: [B] token IDs at step t-1
        Returns:
            logits: [B, V]
            next_state: updated recurrent hidden state
            attn_w: [B, S] or None
        """
        tok_emb = self.dropout(self.embedding(prev_tokens))  # [B, d_emb]
        if self.use_attention:
            top_h = self._top_hidden(dec_state)
            ctx, attn_w = self.attention(
                dec_state=top_h,
                enc_outputs=memory["enc_outputs"],
                enc_proj=memory["enc_proj"],
                src_pad_mask=memory["src_pad_mask"],
            )
            rnn_in = torch.cat([tok_emb, ctx], dim=-1).unsqueeze(1)  # [B, 1, d_emb + 2H]
            rnn_out, next_state = self.decoder(rnn_in, dec_state)
            rnn_out = rnn_out.squeeze(1)  # [B, H]
            combined = torch.cat([rnn_out, ctx, tok_emb], dim=-1)
            feat = torch.tanh(self.pre_output(self.dropout(combined)))
        else:
            attn_w = None
            rnn_in = tok_emb.unsqueeze(1)  # [B, 1, d_emb]
            rnn_out, next_state = self.decoder(rnn_in, dec_state)
            rnn_out = rnn_out.squeeze(1)
            feat = torch.tanh(self.pre_output(self.dropout(rnn_out)))

        logits = self.output_head(feat)  # [B, V]
        return logits, next_state, (attn_w if return_attn else None)

    def forward(
        self,
        src_ids: torch.Tensor,
        trg_ids: torch.Tensor,
        src_lens: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 1.0,
        return_attn: bool = False,
        src_embeds_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass predicting trg_ids[:, 1:] from trg_ids[:, :-1].

        Returns:
            logits: [B, T-1, V]
            attn_all: [B, T-1, S] if return_attn and use_attention else None
        """
        memory = self.encode(
            src_ids=src_ids,
            src_lens=src_lens,
            src_embeds_override=src_embeds_override,
        )
        dec_state = memory["dec_state"]
        bsz, trg_len = trg_ids.shape

        # Fast parallel decoder path when Vanilla RNN (no attention) and teacher_forcing_ratio == 1.0
        if (not self.use_attention) and teacher_forcing_ratio >= 1.0:
            dec_in_emb = self.dropout(self.embedding(trg_ids[:, :-1]))  # [B, T-1, d_emb]
            rnn_out, _ = self.decoder(dec_in_emb, dec_state)
            feat = torch.tanh(self.pre_output(self.dropout(rnn_out.contiguous())))
            logits = self.output_head(feat)
            return logits, None

        logits_steps = []
        attn_steps = []
        input_tok = trg_ids[:, 0]  # <bos>
        for t in range(1, trg_len):
            step_logits, dec_state, attn_w = self.decode_step(
                prev_tokens=input_tok,
                dec_state=dec_state,
                memory=memory,
                return_attn=return_attn,
            )
            logits_steps.append(step_logits)
            if return_attn and attn_w is not None:
                attn_steps.append(attn_w)
            use_tf = (teacher_forcing_ratio >= 1.0) or (
                teacher_forcing_ratio > 0.0 and random.random() < teacher_forcing_ratio
            )
            input_tok = trg_ids[:, t] if use_tf else step_logits.argmax(dim=-1)

        logits = torch.stack(logits_steps, dim=1)  # [B, T-1, V]
        attn_all = torch.stack(attn_steps, dim=1) if (return_attn and attn_steps) else None
        return logits, attn_all
