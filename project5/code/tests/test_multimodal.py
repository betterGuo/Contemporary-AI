"""Unit tests for Lab 5 Multimodal Sentiment Analysis pipeline, models, and test-file contract."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
import torch
import torch.nn as nn

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from multimodal.data import (
    clean_tweet_text,
    decode_tweet_bytes,
    load_project5_samples,
    make_stratified_split,
)
from multimodal.models.fusion import TokenToPatchCrossAttention
from multimodal.train_eval import compute_classification_metrics, write_and_verify_test_predictions


def _find_project5_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "project5"
        if (cand / "train.txt").exists() and (cand / "test_without_label.txt").exists():
            return cand
    return here.parents[3] / "project5"


class TestLab5MultimodalSuite(unittest.TestCase):
    def test_01_gb18030_decoding_cascade_zero_errors(self) -> None:
        # Real byte sequence from 4597.txt (gb18030 ellipsis \xa1\xad) and 2020.txt (Japanese kanji)
        raw_ellipsis = b"Attack! #Safety http://t.co/N8\xa1\xad\r\n"
        txt1, enc1 = decode_tweet_bytes(raw_ellipsis)
        self.assertEqual(enc1, "gb18030")
        self.assertIn("…", txt1)

        p5 = _find_project5_dir()
        if (p5 / "train.txt").exists():
            tr, te, summary = load_project5_samples(p5)
            self.assertEqual(len(tr), 4000)
            self.assertEqual(len(te), 511)
            self.assertEqual(sum(summary["encoding_counts_all_4511"].values()), 4511)
            self.assertGreaterEqual(summary["num_same_text_conflict_groups"], 30)

    def test_02_four_text_cleaning_modes(self) -> None:
        sample = "RT @AmitSwami77: Evil eye! #WeDemandSafety4Bapuji http://t.co/N8…"
        c_raw = clean_tweet_text(sample, "raw")
        c_norm = clean_tweet_text(sample, "norm")
        c_split = clean_tweet_text(sample, "hashtag_split")
        c_over = clean_tweet_text(sample, "overclean")

        self.assertTrue(c_raw.startswith("RT @AmitSwami77"))
        self.assertNotIn("RT @", c_norm)
        self.assertIn("http", c_norm)
        self.assertIn("We Demand Safety 4 Bapuji", c_split)
        self.assertNotIn("WeDemandSafety", c_over)
        self.assertNotIn("!", c_over)

    def test_03_stratified_split_preserves_class_proportions(self) -> None:
        p5 = _find_project5_dir()
        if not (p5 / "train.txt").exists():
            self.skipTest("project5 raw data not present in clean-room directory.")
        tr_all, _, _ = load_project5_samples(p5)
        tr, va = make_stratified_split(tr_all, val_ratio=0.2, seed=42)
        self.assertEqual(len(tr), 3200)
        self.assertEqual(len(va), 800)
        # Neutral is 419 / 4000 -> 20% of 419 is 83 or 84
        va_neu = sum(1 for s in va if s.label_str == "neutral")
        self.assertIn(va_neu, (83, 84))

    def test_04_token_to_patch_cross_attention_shapes_and_normalization(self) -> None:
        torch.manual_seed(42)
        attn = TokenToPatchCrossAttention(d_model=64, n_heads=4, dropout=0.0)
        attn.eval()
        txt_seq = torch.randn(3, 12, 64)
        txt_mask = torch.ones(3, 12, dtype=torch.long)
        txt_mask[:, 8:] = 0
        patches = torch.randn(3, 49, 64)
        summary, p_map = attn(txt_seq, txt_mask, patches)
        self.assertEqual(summary.shape, (3, 64))
        self.assertEqual(p_map.shape, (3, 49))
        sums = p_map.sum(dim=-1)
        self.assertTrue(torch.allclose(sums, torch.ones_like(sums), atol=1e-5))

    def test_05_test_prediction_writer_512_line_contract(self) -> None:
        p5 = _find_project5_dir()
        if not (p5 / "test_without_label.txt").exists():
            self.skipTest("test_without_label.txt template not present.")
        lines = (p5 / "test_without_label.txt").read_text(encoding="utf-8").splitlines()[1:]
        dummy_preds = {line.split(",")[0]: (i % 3) for i, line in enumerate(lines) if line.strip()}
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "test_without_label.txt"
            audit = write_and_verify_test_predictions(p5 / "test_without_label.txt", out_file, dummy_preds)
            self.assertTrue(audit["contract_verified"])
            self.assertEqual(audit["total_lines"], 512)
            self.assertEqual(audit["num_predictions"], 511)

    def test_06_metrics_computation(self) -> None:
        m = compute_classification_metrics([0, 1, 2, 2], [0, 1, 2, 0])
        self.assertEqual(m["accuracy"], 75.0)
        self.assertEqual(m["f1_neutral"], 100.0)


if __name__ == "__main__":
    unittest.main()
