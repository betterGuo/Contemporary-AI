"""Comprehensive unit tests for Lab 4 Seq2Seq models, tokenizers, causal masks, and KV-Cache."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from seq2seq.data import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    TranslationPair,
    JointBPETokenizer,
    WordLevelTokenizer,
    load_multi30k_splits,
)
from seq2seq.decoding import beam_search_single, greedy_decode_batch
from seq2seq.metrics import compute_lexical_metrics
from seq2seq.models.factory import MODEL_PRESETS, build_model, count_parameters


_HERE = Path(__file__).resolve()
CACHE_DIR = (
    _HERE.parents[3] / ".cache_local"
    if (len(_HERE.parents) >= 4 and (_HERE.parents[3] / ".cache_local").exists())
    else _HERE.parents[2] / ".cache_local"
)


class TestSeq2SeqSuite(unittest.TestCase):
    def test_01_official_split_counts(self) -> None:
        data_dir = CACHE_DIR / "multi30k"
        if not (data_dir / "train.jsonl").exists():
            self.skipTest("Multi30k not yet cached; run `python code/download_assets.py` first.")
        splits = load_multi30k_splits(data_dir)
        self.assertEqual(len(splits["train"]), 29000)
        self.assertEqual(len(splits["validation"]), 1014)
        self.assertEqual(len(splits["test"]), 1000)

    def test_02_bpe_and_word_tokenizers_lossless(self) -> None:
        sample_pairs = [
            TranslationPair("Zwei junge weiße Männer sind im Freien.", "Two young, White males are outside."),
            TranslationPair("Ein kleines Mädchen klettert in ein Spielhaus.", "A little girl climbing into a wooden playhouse."),
        ] * 30
        bpe = JointBPETokenizer.train_from_pairs(sample_pairs, vocab_size=200, min_frequency=1)
        ids = bpe.encode_src("Zwei junge weiße Männer sind im Freien.")
        self.assertEqual(ids[0], BOS_ID)
        self.assertEqual(ids[-1], EOS_ID)
        decoded = bpe.decode(ids)
        self.assertEqual(decoded, "Zwei junge weiße Männer sind im Freien.")

        word_tok = WordLevelTokenizer.train_from_pairs(sample_pairs, max_vocab_size=200, min_frequency=1)
        w_ids = word_tok.encode_trg("Two young, White males are outside.")
        self.assertIn("White", word_tok.decode(w_ids))

    def test_03_iso_parameter_alignment_under_one_percent(self) -> None:
        """All 6 core/variant models must share embedding budget and align total params within < 1%."""
        counts = {}
        for name in MODEL_PRESETS:
            m = build_model(name, vocab_size=4000)
            counts[name] = count_parameters(m)
            print(f"[Param Audit] {name:28s} -> {counts[name]}")

        ref_total = counts["m3_transformer_postln"]["total"]
        ref_emb = counts["m3_transformer_postln"]["embedding_and_head"]
        for name, info in counts.items():
            self.assertEqual(
                info["embedding_and_head"],
                ref_emb,
                f"{name} embedding+head {info['embedding_and_head']} != {ref_emb}",
            )
            rel_diff = abs(info["total"] - ref_total) / float(ref_total)
            self.assertLess(
                rel_diff,
                0.01,
                f"{name} total params {info['total']} differs from Transformer {ref_total} by {100*rel_diff:.2f}% (>1%)",
            )

    def test_04_transformer_causal_mask_no_future_leakage(self) -> None:
        """Perturbing future target tokens must not alter past/present logits."""
        torch.manual_seed(123)
        for preset in ("m3_transformer_postln", "t2_transformer_modern"):
            model = build_model(preset, vocab_size=256, d_model=48, n_heads=4, d_ff=96, n_enc_layers=2, n_dec_layers=2)
            model.eval()
            src = torch.tensor([[BOS_ID, 12, 34, 56, EOS_ID, PAD_ID]])
            trg_a = torch.tensor([[BOS_ID, 10, 20, 30, 40, 50, EOS_ID]])
            trg_b = torch.tensor([[BOS_ID, 10, 20, 30, 99, 88, EOS_ID]])  # altered at index >= 4

            with torch.no_grad():
                logits_a, _ = model(src, trg_a)
                logits_b, _ = model(src, trg_b)

            # Positions 0, 1, 2, 3 in logits predict trg[:, 1..4] using inputs trg[:, 0..3] ([BOS,10,20,30])
            max_diff = (logits_a[:, :4, :] - logits_b[:, :4, :]).abs().max().item()
            self.assertLess(max_diff, 1e-5, f"Causal leakage detected in {preset}: diff={max_diff}")

    def test_05_kv_cache_matches_full_prefix_decoding(self) -> None:
        """KV-Cache greedy decoding must match naive prefix-recomputation token-for-token."""
        torch.manual_seed(2026)
        for preset in ("m3_transformer_postln", "t1_transformer_preln_rms", "t2_transformer_modern"):
            model = build_model(preset, vocab_size=128, d_model=48, n_heads=4, d_ff=96, n_enc_layers=2, n_dec_layers=2)
            model.eval()
            src = torch.tensor(
                [
                    [BOS_ID, 11, 22, 33, 44, EOS_ID, PAD_ID],
                    [BOS_ID, 55, 66, 77, 88, 99, EOS_ID],
                ]
            )
            lens = torch.tensor([6, 7])
            cached_seqs, _ = greedy_decode_batch(model, src, src_lens=lens, max_new_tokens=12, use_kv_cache=True)
            naive_seqs, _ = greedy_decode_batch(model, src, src_lens=lens, max_new_tokens=12, use_kv_cache=False)
            self.assertEqual(cached_seqs, naive_seqs, f"KV-Cache mismatch in {preset}")

    def test_06_rnn_forward_and_beam_search(self) -> None:
        torch.manual_seed(7)
        for preset in ("m1_vanilla_gru", "m1b_vanilla_lstm", "m2_attn_gru"):
            model = build_model(preset, vocab_size=120, d_emb=32, hidden_dim=40, n_layers=2)
            src = torch.tensor([[BOS_ID, 14, 25, 36, EOS_ID, PAD_ID], [BOS_ID, 7, 8, 9, 10, EOS_ID]])
            lens = torch.tensor([5, 6])
            trg = torch.tensor([[BOS_ID, 4, 5, 6, EOS_ID], [BOS_ID, 11, 12, EOS_ID, PAD_ID]])
            logits, attn = model(src, trg, src_lens=lens, teacher_forcing_ratio=0.5, return_attn=True)
            self.assertEqual(logits.shape, (2, 4, 120))
            if "attn" in preset:
                self.assertEqual(attn.shape, (2, 4, 6))
            beam_out = beam_search_single(model, src[:1, :5], src_len_1=lens[:1], beam_size=3, max_new_tokens=8)
            self.assertGreater(len(beam_out), 0)

    def test_07_lexical_metrics_sanity(self) -> None:
        hyps = ["A little girl is climbing into a wooden playhouse."]
        refs = ["A little girl climbing into a wooden playhouse."]
        res = compute_lexical_metrics(hyps, refs)
        self.assertGreater(res["bleu4"], 60.0)
        self.assertGreater(res["rouge_l"], 80.0)


if __name__ == "__main__":
    unittest.main()
