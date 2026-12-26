"""Mechanistic diagnostics & causal hypothesis tests for Seq2Seq comparison.

Implements:
1. Per-position source embedding gradient sensitivity ||dL / de_i||_2 across relative source positions.
2. 100-sentence Attention Masking Faithfulness Control (High-Attn vs Low-Attn vs Random-Token masking,
   inspired by Lab 3 Review Case A).
3. Source-length bucket evaluation (BLEU-4, ROUGE-L, BERTScore across 4 length strata).
4. Cross-attention alignment extraction & instance-level error tracking across models.
"""

from __future__ import annotations

import random
from typing import Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seq2seq.data import BOS_ID, EOS_ID, PAD_ID, TranslationPair, simple_word_tokenize
from seq2seq.decoding import greedy_decode_batch
from seq2seq.metrics import evaluate_all_metrics
from seq2seq.models.rnn_seq2seq import RNNSeq2Seq
from seq2seq.models.transformer import ScratchTransformerSeq2Seq


def compute_position_gradient_sensitivity(
    model: RNNSeq2Seq | ScratchTransformerSeq2Seq,
    dataloader,
    device: torch.device,
    num_bins: int = 10,
    min_content_len: int = 10,
    max_batches: int = 15,
) -> dict:
    """Measure ||dL / de_i||_2 wrt source content-token position i in [0, L-1].

    Quantifies how strongly target cross-entropy loss backpropagates to early vs late
    source tokens across Vanilla RNN, Attention RNN, and Transformer variants.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    bin_raw: list[list[float]] = [[] for _ in range(num_bins)]
    bin_rel: list[list[float]] = [[] for _ in range(num_bins)]

    for b_idx, batch in enumerate(dataloader):
        if b_idx >= max_batches:
            break
        src_ids = batch["src_ids"].to(device)
        src_lens = batch["src_lens"].to(device)
        trg_ids = batch["trg_ids"].to(device)

        model.zero_grad(set_to_none=True)
        src_emb = model.embed_src(src_ids).detach().clone().requires_grad_(True)
        logits, _ = model(
            src_ids,
            trg_ids,
            src_lens=src_lens,
            teacher_forcing_ratio=1.0,
            src_embeds_override=src_emb,
        )
        targets = trg_ids[:, 1:].contiguous()
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        loss.backward()

        grad_norms = src_emb.grad.detach().norm(p=2, dim=-1).cpu().numpy()  # [B, S]
        s_lens = src_lens.cpu().numpy()

        for i in range(src_ids.size(0)):
            # Exclude <bos> at index 0 and <eos> at index s_lens[i] - 1
            content_len = int(s_lens[i]) - 2
            if content_len < min_content_len:
                continue
            g_seq = grad_norms[i, 1 : 1 + content_len]
            seq_mean = float(np.mean(g_seq)) + 1e-12
            for pos_idx, g_val in enumerate(g_seq):
                rel_pos = pos_idx / float(max(1, content_len - 1))
                b = min(num_bins - 1, int(rel_pos * num_bins))
                bin_raw[b].append(float(g_val))
                bin_rel[b].append(float(g_val) / seq_mean)

    centers = [round((b + 0.5) / num_bins, 2) for b in range(num_bins)]
    raw_means = [round(float(np.mean(vals)) if vals else 0.0, 6) for vals in bin_raw]
    rel_means = [round(float(np.mean(vals)) if vals else 0.0, 4) for vals in bin_rel]
    rel_stds = [round(float(np.std(vals)) if vals else 0.0, 4) for vals in bin_rel]
    start_to_end_ratio = round(rel_means[0] / max(1e-8, rel_means[-1]), 4)

    return {
        "bin_centers": centers,
        "raw_grad_norm_mean": raw_means,
        "normalized_grad_mean": rel_means,
        "normalized_grad_std": rel_stds,
        "start_to_end_ratio": start_to_end_ratio,
        "num_token_samples": int(sum(len(v) for v in bin_rel)),
    }


@torch.no_grad()
def run_attention_masking_audit(
    model: RNNSeq2Seq | ScratchTransformerSeq2Seq,
    pairs: Sequence[TranslationPair],
    tokenizer,
    device: torch.device,
    num_sentences: int = 100,
    seed: int = 42,
) -> dict:
    """Quantitative causal check of cross-attention heatmaps on 100 test sentences.

    At each evaluated target content-token step t:
    - Identifies top-1 highest-attention source content token, lowest-attention source content token,
      and a uniformly random source content token.
    - Masks exactly ONE source content token embedding (replacing it with the zero vector,
      keeping perturbation budget strictly 1 token across all 3 conditions).
    - Measures drop in predicted probability of original top-1 target token:
      Delta_p = p_orig(y_hat_t) - p_masked(y_hat_t) (in percentage points) and top-1 prediction flip rate.
    """
    model.eval()
    rng = random.Random(seed)

    # Filter test sentences with >= 6 content tokens so top/low/random are distinct
    eligible = []
    for p in pairs:
        s_ids = tokenizer.encode_src(p.src)
        t_ids = tokenizer.encode_trg(p.trg)
        if (len(s_ids) - 2) >= 6 and (len(t_ids) - 2) >= 4:
            eligible.append((s_ids, t_ids))
    rng.shuffle(eligible)
    selected = eligible[:num_sentences]

    drops = {"high_attn": [], "low_attn": [], "random": []}
    flips = {"high_attn": [], "low_attn": [], "random": []}

    for s_ids, t_ids in selected:
        src_tensor = torch.tensor([s_ids], dtype=torch.long, device=device)
        src_len = torch.tensor([len(s_ids)], dtype=torch.long, device=device)
        trg_tensor = torch.tensor([t_ids], dtype=torch.long, device=device)

        base_emb = model.embed_src(src_tensor)  # [1, S, D]
        logits_orig, attn_raw = model(
            src_tensor,
            trg_tensor,
            src_lens=src_len,
            teacher_forcing_ratio=1.0,
            return_attn=True,
            src_embeds_override=base_emb,
        )
        if attn_raw is None:
            raise ValueError("Model did not return cross-attention weights.")

        # Extract [T-1, S] cross-attention map
        if isinstance(model, RNNSeq2Seq):
            attn_map = attn_raw[0]  # [T-1, S]
        else:
            # attn_raw: [1, L_dec, H, T-1, S] -> average over last decoder layer's heads (or all layers/heads)
            attn_map = attn_raw[0].mean(dim=(0, 1))  # [T-1, S]

        probs_orig = F.softmax(logits_orig[0], dim=-1)  # [T-1, V]
        valid_src_positions = list(range(1, len(s_ids) - 1))  # exclude <bos>, <eos>
        # Evaluate target content steps (excluding final <eos> prediction step)
        eval_t_steps = list(range(0, len(t_ids) - 2))

        sent_drops = {"high_attn": [], "low_attn": [], "random": []}
        sent_flips = {"high_attn": [], "low_attn": [], "random": []}

        for t in eval_t_steps:
            y_hat = int(probs_orig[t].argmax(dim=-1).item())
            p0 = float(probs_orig[t, y_hat].item())
            step_attn = attn_map[t, valid_src_positions]  # [S_content]

            hi_pos = valid_src_positions[int(step_attn.argmax().item())]
            lo_pos = valid_src_positions[int(step_attn.argmin().item())]
            rand_pos = rng.choice(valid_src_positions)

            for cond_name, mask_pos in (
                ("high_attn", hi_pos),
                ("low_attn", lo_pos),
                ("random", rand_pos),
            ):
                pert_emb = base_emb.clone()
                pert_emb[0, mask_pos, :] = 0.0
                logits_pert, _ = model(
                    src_tensor,
                    trg_tensor,
                    src_lens=src_len,
                    teacher_forcing_ratio=1.0,
                    return_attn=False,
                    src_embeds_override=pert_emb,
                )
                probs_pert = F.softmax(logits_pert[0, t], dim=-1)
                p_new = float(probs_pert[y_hat].item())
                new_hat = int(probs_pert.argmax(dim=-1).item())

                sent_drops[cond_name].append(100.0 * (p0 - p_new))
                sent_flips[cond_name].append(100.0 * float(new_hat != y_hat))

        for k in drops:
            drops[k].append(float(np.mean(sent_drops[k])))
            flips[k].append(float(np.mean(sent_flips[k])))

    summary = {"num_sentences": len(selected), "conditions": {}}
    for k in ("high_attn", "low_attn", "random"):
        arr_d = np.array(drops[k], dtype=np.float64)
        arr_f = np.array(flips[k], dtype=np.float64)
        summary["conditions"][k] = {
            "prob_drop_pct_mean": round(float(arr_d.mean()), 2),
            "prob_drop_pct_std": round(float(arr_d.std(ddof=1)), 2),
            "flip_rate_pct_mean": round(float(arr_f.mean()), 2),
        }
    return summary


def evaluate_length_buckets(
    sources: Sequence[str],
    references: Sequence[str],
    model_hypotheses: dict[str, Sequence[str]],
    device: str | None = None,
) -> dict:
    """Partition test sentences by German source word length and compute BLEU-4, ROUGE-L, BERTScore."""
    buckets = [
        ("short_le10", "≤10 词", lambda n: n <= 10),
        ("med_11_14", "11–14 词", lambda n: 11 <= n <= 14),
        ("long_15_18", "15–18 词", lambda n: 15 <= n <= 18),
        ("vlong_ge19", "≥19 词", lambda n: n >= 19),
    ]
    src_lens = [len(simple_word_tokenize(s)) for s in sources]

    results = {}
    for b_key, b_label, pred_fn in buckets:
        idxs = [i for i, n in enumerate(src_lens) if pred_fn(n)]
        b_refs = [references[i] for i in idxs]
        b_entry = {
            "label": b_label,
            "count": len(idxs),
            "mean_src_words": round(float(np.mean([src_lens[i] for i in idxs])), 2) if idxs else 0.0,
            "models": {},
        }
        for m_name, hyps in model_hypotheses.items():
            b_hyps = [hyps[i] for i in idxs]
            b_entry["models"][m_name] = evaluate_all_metrics(
                b_hyps, b_refs, include_bertscore=True, device=device
            )
        results[b_key] = b_entry
    return results


@torch.no_grad()
def extract_attention_example(
    model: RNNSeq2Seq | ScratchTransformerSeq2Seq,
    src_text: str,
    tokenizer,
    device: torch.device,
) -> dict:
    """Decode a single sentence greedily and export aligned source/target tokens + attention matrix."""
    model.eval()
    s_ids = tokenizer.encode_src(src_text)
    src_tensor = torch.tensor([s_ids], dtype=torch.long, device=device)
    src_len = torch.tensor([len(s_ids)], dtype=torch.long, device=device)

    pred_lists, attn_tensor = greedy_decode_batch(
        model,
        src_tensor,
        src_lens=src_len,
        max_new_tokens=50,
        use_kv_cache=True,
        return_attn=True,
    )
    pred_ids = pred_lists[0]
    if EOS_ID in pred_ids:
        cut = pred_ids.index(EOS_ID) + 1
        pred_ids = pred_ids[:cut]

    src_pieces = [p.replace("▁", "") or "_" for p in tokenizer.pieces_from_ids(s_ids)]
    trg_pieces = [p.replace("▁", "") or "_" for p in tokenizer.pieces_from_ids(pred_ids)]
    decoded_text = tokenizer.decode(pred_ids)

    if isinstance(model, RNNSeq2Seq):
        # attn_tensor: [1, T_out, S]
        mat = attn_tensor[0, : len(pred_ids), : len(s_ids)].cpu().numpy().tolist()
        per_head = None
    else:
        # attn_tensor: [1, L_dec, H, T_out, S]
        raw = attn_tensor[0, :, :, : len(pred_ids), : len(s_ids)].cpu().numpy()
        mat = raw.mean(axis=(0, 1)).tolist()
        per_head = raw[-1].tolist()  # Last decoder layer heads: [H, T_out, S]

    return {
        "src_text": src_text,
        "decoded_text": decoded_text,
        "src_pieces": src_pieces,
        "trg_pieces": trg_pieces,
        "attn_mean": mat,
        "attn_last_layer_heads": per_head,
    }
