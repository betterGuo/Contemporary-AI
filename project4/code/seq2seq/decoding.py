"""Autoregressive decoding strategies: Batched Greedy (with/without KV-Cache) and Beam Search."""

from __future__ import annotations

import time
from typing import Sequence
import torch
import torch.nn.functional as F

from seq2seq.data import BOS_ID, EOS_ID, PAD_ID
from seq2seq.models.rnn_seq2seq import RNNSeq2Seq
from seq2seq.models.transformer import ScratchTransformerSeq2Seq


@torch.no_grad()
def greedy_decode_batch(
    model: RNNSeq2Seq | ScratchTransformerSeq2Seq,
    src_ids: torch.Tensor,
    src_lens: torch.Tensor | None = None,
    max_new_tokens: int = 50,
    use_kv_cache: bool = True,
    return_attn: bool = False,
) -> tuple[list[list[int]], torch.Tensor | None]:
    """Batched greedy decoding supporting RNN, Transformer (KV-Cache), and naive Transformer."""
    model.eval()
    device = src_ids.device
    bsz = src_ids.size(0)
    memory = model.encode(src_ids, src_lens=src_lens)

    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    generated: list[torch.Tensor] = []

    if isinstance(model, RNNSeq2Seq):
        dec_state = memory["dec_state"]
        cur_tok = torch.full((bsz,), BOS_ID, dtype=torch.long, device=device)
        attns = []
        for _ in range(max_new_tokens):
            logits, dec_state, attn_w = model.decode_step(
                cur_tok, dec_state, memory, return_attn=return_attn
            )
            logits[:, PAD_ID] = -1e9
            logits[:, BOS_ID] = -1e9
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
            generated.append(next_tok)
            if return_attn and attn_w is not None:
                attns.append(attn_w)
            finished = finished | next_tok.eq(EOS_ID)
            cur_tok = next_tok
            if bool(finished.all()):
                break
        seq_tensor = torch.stack(generated, dim=1) if generated else torch.empty((bsz, 0), dtype=torch.long)
        attn_tensor = torch.stack(attns, dim=1) if (return_attn and attns) else None
        return seq_tensor.cpu().tolist(), attn_tensor

    # Transformer branch
    if use_kv_cache:
        kv_cache = model.init_kv_cache()
        cur_tok = torch.full((bsz,), BOS_ID, dtype=torch.long, device=device)
        attns = []
        for step in range(max_new_tokens):
            logits, kv_cache, attn_w = model.decode_step_cached(
                cur_tok, step_idx=step, memory=memory, kv_cache=kv_cache, return_attn=return_attn
            )
            logits[:, PAD_ID] = -1e9
            logits[:, BOS_ID] = -1e9
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
            generated.append(next_tok)
            if return_attn and attn_w is not None:
                attns.append(attn_w)  # [B, L_dec, H, S]
            finished = finished | next_tok.eq(EOS_ID)
            cur_tok = next_tok
            if bool(finished.all()):
                break
        seq_tensor = torch.stack(generated, dim=1) if generated else torch.empty((bsz, 0), dtype=torch.long)
        # [B, T_out, L_dec, H, S] -> permute to [B, L_dec, H, T_out, S]
        attn_tensor = (
            torch.stack(attns, dim=1).permute(0, 2, 3, 1, 4).contiguous()
            if (return_attn and attns)
            else None
        )
        return seq_tensor.cpu().tolist(), attn_tensor

    # Naive prefix-recomputation Transformer decoding (for KV-Cache speedup comparison)
    prefix = torch.full((bsz, 1), BOS_ID, dtype=torch.long, device=device)
    last_attn = None
    for _ in range(max_new_tokens):
        all_logits, last_attn = model.decode_full(prefix, memory=memory, return_attn=return_attn)
        logits = all_logits[:, -1, :]
        logits[:, PAD_ID] = -1e9
        logits[:, BOS_ID] = -1e9
        next_tok = logits.argmax(dim=-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
        generated.append(next_tok)
        prefix = torch.cat([prefix, next_tok.unsqueeze(1)], dim=1)
        finished = finished | next_tok.eq(EOS_ID)
        if bool(finished.all()):
            break
    seq_tensor = torch.stack(generated, dim=1) if generated else torch.empty((bsz, 0), dtype=torch.long)
    return seq_tensor.cpu().tolist(), last_attn


def _gnmt_length_norm(length: int, alpha: float) -> float:
    if alpha <= 0.0:
        return 1.0
    return ((5.0 + length) / 6.0) ** alpha


@torch.no_grad()
def beam_search_single(
    model: RNNSeq2Seq | ScratchTransformerSeq2Seq,
    src_ids_1: torch.Tensor,
    src_len_1: torch.Tensor | None = None,
    beam_size: int = 4,
    length_penalty: float = 0.6,
    max_new_tokens: int = 50,
) -> list[int]:
    """Length-normalized Beam Search on a single source sentence [1, S]."""
    if beam_size <= 1:
        seqs, _ = greedy_decode_batch(model, src_ids_1, src_lens=src_len_1, max_new_tokens=max_new_tokens)
        return seqs[0]

    model.eval()
    device = src_ids_1.device
    base_mem = model.encode(src_ids_1, src_lens=src_len_1)

    if isinstance(model, RNNSeq2Seq):
        # beam entry: (cum_logprob, token_list, dec_state, done)
        beams: list[tuple[float, list[int], object, bool]] = [
            (0.0, [BOS_ID], base_mem["dec_state"], False)
        ]
        for _ in range(max_new_tokens):
            if all(b[3] for b in beams):
                break
            candidates: list[tuple[float, list[int], object, bool]] = []
            active_idx = [i for i, b in enumerate(beams) if not b[3]]
            for i, b in enumerate(beams):
                if b[3]:
                    candidates.append(b)
            if active_idx:
                act_bsz = len(active_idx)
                prev_toks = torch.tensor([beams[i][1][-1] for i in active_idx], dtype=torch.long, device=device)
                if model.cell_type == "gru":
                    stacked_state = torch.cat([beams[i][2] for i in active_idx], dim=1)
                else:
                    stacked_state = (
                        torch.cat([beams[i][2][0] for i in active_idx], dim=1),
                        torch.cat([beams[i][2][1] for i in active_idx], dim=1),
                    )
                exp_mem = {
                    "enc_outputs": base_mem["enc_outputs"].expand(act_bsz, -1, -1),
                    "enc_proj": base_mem["enc_proj"].expand(act_bsz, -1, -1) if base_mem["enc_proj"] is not None else None,
                    "src_pad_mask": base_mem["src_pad_mask"].expand(act_bsz, -1),
                }
                logits, next_state, _ = model.decode_step(prev_toks, stacked_state, exp_mem)
                logits[:, PAD_ID] = -1e9
                logits[:, BOS_ID] = -1e9
                log_probs = F.log_softmax(logits, dim=-1)
                top_lp, top_ids = log_probs.topk(beam_size, dim=-1)

                for local_k, beam_i in enumerate(active_idx):
                    old_lp, old_seq, _, _ = beams[beam_i]
                    if model.cell_type == "gru":
                        st_k = next_state[:, local_k : local_k + 1, :].contiguous()
                    else:
                        st_k = (
                            next_state[0][:, local_k : local_k + 1, :].contiguous(),
                            next_state[1][:, local_k : local_k + 1, :].contiguous(),
                        )
                    for r in range(beam_size):
                        tok_id = int(top_ids[local_k, r].item())
                        new_lp = old_lp + float(top_lp[local_k, r].item())
                        new_seq = old_seq + [tok_id]
                        candidates.append((new_lp, new_seq, st_k, tok_id == EOS_ID))

            candidates.sort(
                key=lambda item: item[0] / _gnmt_length_norm(max(1, len(item[1]) - 1), length_penalty),
                reverse=True,
            )
            beams = candidates[:beam_size]
        best_seq = beams[0][1][1:]
        return best_seq

    # Transformer Beam Search with O(1) incremental KV-Cache beam gathering
    kv_cache = model.init_kv_cache()
    # Active beams store: (cum_logprob, token_list, cache_slot_idx)
    active_beams: list[tuple[float, list[int], int]] = [(0.0, [BOS_ID], 0)]
    finished_beams: list[tuple[float, list[int]]] = []

    for step in range(max_new_tokens):
        if not active_beams:
            break
        act_bsz = len(active_beams)
        slot_idx = torch.tensor([b[2] for b in active_beams], dtype=torch.long, device=device)
        for lyr_cache in kv_cache:
            if "self_k" in lyr_cache:
                lyr_cache["self_k"] = lyr_cache["self_k"].index_select(0, slot_idx).contiguous()
                lyr_cache["self_v"] = lyr_cache["self_v"].index_select(0, slot_idx).contiguous()
            if "cross_k" in lyr_cache:
                lyr_cache["cross_k"] = base_mem["enc_out"].new_empty(0)  # reset if batch changed
                del lyr_cache["cross_k"]
                if "cross_v" in lyr_cache:
                    del lyr_cache["cross_v"]

        last_toks = torch.tensor([b[1][-1] for b in active_beams], dtype=torch.long, device=device)
        exp_mem = {
            "enc_out": base_mem["enc_out"].expand(act_bsz, -1, -1),
            "src_pad_mask": base_mem["src_pad_mask"].expand(act_bsz, -1),
        }
        logits, kv_cache, _ = model.decode_step_cached(
            last_toks, step_idx=step, memory=exp_mem, kv_cache=kv_cache, return_attn=False
        )
        logits[:, PAD_ID] = -1e9
        logits[:, BOS_ID] = -1e9
        log_probs = F.log_softmax(logits, dim=-1)
        top_lp, top_ids = log_probs.topk(beam_size, dim=-1)

        # Pool finished + new candidates and keep top `beam_size` overall
        pool: list[tuple[float, float, list[int], int, bool]] = [
            (
                fb[0] / _gnmt_length_norm(max(1, len(fb[1]) - 1), length_penalty),
                fb[0],
                fb[1],
                -1,
                True,
            )
            for fb in finished_beams
        ]
        for local_k, (old_lp, old_seq, _) in enumerate(active_beams):
            for r in range(beam_size):
                tok_id = int(top_ids[local_k, r].item())
                new_lp = old_lp + float(top_lp[local_k, r].item())
                new_seq = old_seq + [tok_id]
                norm_score = new_lp / _gnmt_length_norm(max(1, len(new_seq) - 1), length_penalty)
                pool.append((norm_score, new_lp, new_seq, local_k, tok_id == EOS_ID))

        pool.sort(key=lambda item: item[0], reverse=True)
        top_pool = pool[:beam_size]
        finished_beams = [(item[1], item[2]) for item in top_pool if item[4]]
        active_beams = [(item[1], item[2], item[3]) for item in top_pool if not item[4]]
        if len(finished_beams) == beam_size:
            break

    final_cands = finished_beams + [(b[0], b[1]) for b in active_beams]
    final_cands.sort(
        key=lambda item: item[0] / _gnmt_length_norm(max(1, len(item[1]) - 1), length_penalty),
        reverse=True,
    )
    return final_cands[0][1][1:]


def decode_dataset(
    model: RNNSeq2Seq | ScratchTransformerSeq2Seq,
    dataloader,
    tokenizer,
    device: torch.device,
    beam_size: int = 1,
    length_penalty: float = 0.6,
    max_new_tokens: int = 50,
    use_kv_cache: bool = True,
) -> dict:
    """Decode an entire DataLoader and return hypotheses, references, and latency metrics."""
    model.eval()
    hyps: list[str] = []
    refs: list[str] = []
    srcs: list[str] = []

    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()

    for batch in dataloader:
        src_ids = batch["src_ids"].to(device)
        src_lens = batch["src_lens"].to(device)
        if beam_size <= 1:
            pred_id_lists, _ = greedy_decode_batch(
                model,
                src_ids,
                src_lens=src_lens,
                max_new_tokens=max_new_tokens,
                use_kv_cache=use_kv_cache,
            )
        else:
            pred_id_lists = []
            for i in range(src_ids.size(0)):
                s_len = int(src_lens[i].item())
                s_1 = src_ids[i : i + 1, :s_len]
                l_1 = src_lens[i : i + 1]
                pred_id_lists.append(
                    beam_search_single(
                        model,
                        s_1,
                        src_len_1=l_1,
                        beam_size=beam_size,
                        length_penalty=length_penalty,
                        max_new_tokens=max_new_tokens,
                    )
                )

        for pred_ids in pred_id_lists:
            hyps.append(tokenizer.decode(pred_ids))
        refs.extend(batch["trg_texts"])
        srcs.extend(batch["src_texts"])

    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    num_sents = max(1, len(hyps))

    return {
        "sources": srcs,
        "references": refs,
        "hypotheses": hyps,
        "total_decode_sec": round(elapsed, 4),
        "ms_per_sentence": round(1000.0 * elapsed / num_sents, 3),
    }
