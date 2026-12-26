"""End-to-end reproducible experiment orchestrator for Lab 4 Seq2Seq.

Stages:
  --stage smoke        1-epoch MPS/CPU verification across all model presets
  --stage main         3 paired seeds (42, 2026, 3407) x core iso-parameter architectures
  --stage ablations    Exp A (Word vs BPE), Exp B (T0->T1->T1.5->T2 + high-LR stability),
                       Exp C (LR, Label Smoothing, Teacher Forcing, Beam Search & KV-Cache)
  --stage diagnostics  Exp D (Position gradient sensitivity + 100-sent attention masking audit),
                       Exp E (Length-bucket degradation + instance-level tracking & heatmaps)
  --stage all          Execute main + ablations + diagnostics sequentially

All intermediate checkpoints stay in `.cache_local/checkpoints/` (never packaged into submission zip),
while clean summary JSONs are written to `results/` for plotting and verification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import numpy as np
import torch

from seq2seq.data import (
    JointBPETokenizer,
    WordLevelTokenizer,
    build_dataloaders,
    compute_corpus_stats,
    load_multi30k_splits,
    simple_word_tokenize,
)
from seq2seq.decoding import decode_dataset, greedy_decode_batch
from seq2seq.diagnostics import (
    compute_position_gradient_sensitivity,
    evaluate_length_buckets,
    extract_attention_example,
    run_attention_masking_audit,
)
from seq2seq.metrics import evaluate_all_metrics
from seq2seq.models.factory import MODEL_PRESETS, build_model, count_parameters
from seq2seq.train import TrainConfig, set_seed, train_and_validate


def _resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    if len(here.parents) >= 3 and (here.parents[2] / ".cache_local").exists():
        return here.parents[2]
    return here.parents[1]


ROOT_DIR = _resolve_project_root()
CACHE_DIR = ROOT_DIR / ".cache_local"
RESULTS_DIR = ROOT_DIR / "results"
CKPT_DIR = CACHE_DIR / "checkpoints"


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_or_train_bpe(splits: dict, vocab_size: int = 4000) -> JointBPETokenizer:
    tok_path = CACHE_DIR / "tokenizers" / f"joint_bpe_{vocab_size}.json"
    if tok_path.exists():
        return JointBPETokenizer.load(tok_path)
    return JointBPETokenizer.train_from_pairs(
        splits["train"], vocab_size=vocab_size, min_frequency=2, save_path=tok_path
    )


def get_or_train_word_tok(splits: dict, max_vocab_size: int = 4000) -> WordLevelTokenizer:
    tok_path = CACHE_DIR / "tokenizers" / f"joint_word_{max_vocab_size}.json"
    if tok_path.exists():
        return WordLevelTokenizer.load(tok_path)
    return WordLevelTokenizer.train_from_pairs(
        splits["train"], max_vocab_size=max_vocab_size, min_frequency=2, save_path=tok_path
    )


def run_single_experiment(
    cfg: TrainConfig,
    splits: dict,
    tokenizer,
    device: torch.device,
    eval_beam_size: int = 1,
    eval_length_penalty: float = 0.6,
    force: bool = False,
) -> dict:
    """Train (or reload cached result) and evaluate on official 1,000-sentence test split."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / f"{cfg.exp_name}.json"
    if out_json.exists() and not force:
        print(f"[Skip/Cached] {cfg.exp_name} -> {out_json.name}")
        with out_json.open("r", encoding="utf-8") as f:
            return json.load(f)

    dataloaders = build_dataloaders(
        splits,
        tokenizer,
        batch_size=cfg.batch_size,
        eval_batch_size=256,
        seed=cfg.seed,
    )
    overrides = {}
    if cfg.dropout is not None:
        overrides["dropout"] = cfg.dropout
    model = build_model(cfg.preset_name, vocab_size=tokenizer.vocab_size, **overrides)

    train_summary = train_and_validate(
        model=model,
        dataloaders=dataloaders,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        ckpt_dir=CKPT_DIR,
    )

    # Greedy test evaluation (standard apples-to-apples baseline)
    test_greedy = decode_dataset(
        model,
        dataloaders["test"],
        tokenizer,
        device=device,
        beam_size=1,
        use_kv_cache=True,
    )
    greedy_metrics = evaluate_all_metrics(
        test_greedy["hypotheses"],
        test_greedy["references"],
        include_bertscore=True,
        device=str(device),
    )

    result = {
        "exp_name": cfg.exp_name,
        "preset_name": cfg.preset_name,
        "preset_label": MODEL_PRESETS[cfg.preset_name]["label"],
        "vocab_size": tokenizer.vocab_size,
        "train_summary": train_summary,
        "test_greedy": {
            "metrics": greedy_metrics,
            "total_decode_sec": test_greedy["total_decode_sec"],
            "ms_per_sentence": test_greedy["ms_per_sentence"],
        },
    }

    if eval_beam_size > 1:
        test_beam = decode_dataset(
            model,
            dataloaders["test"],
            tokenizer,
            device=device,
            beam_size=eval_beam_size,
            length_penalty=eval_length_penalty,
        )
        beam_metrics = evaluate_all_metrics(
            test_beam["hypotheses"],
            test_beam["references"],
            include_bertscore=True,
            device=str(device),
        )
        result["test_beam"] = {
            "beam_size": eval_beam_size,
            "length_penalty": eval_length_penalty,
            "metrics": beam_metrics,
            "total_decode_sec": test_beam["total_decode_sec"],
            "ms_per_sentence": test_beam["ms_per_sentence"],
        }

    # Save predictions separately in `.cache_local/predictions` for bucket & case-study analysis
    pred_dir = CACHE_DIR / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    with (pred_dir / f"{cfg.exp_name}_test_preds.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "sources": test_greedy["sources"],
                "references": test_greedy["references"],
                "greedy_hypotheses": test_greedy["hypotheses"],
                "beam_hypotheses": test_beam["hypotheses"] if eval_beam_size > 1 else None,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(
        f"[Done] {cfg.exp_name} | BestValBLEU4={train_summary['best_val_bleu4']:.2f} | "
        f"Test Greedy BLEU4={greedy_metrics['bleu4']:.2f}, ROUGE-L={greedy_metrics['rouge_l']:.2f}, "
        f"BERTScore={greedy_metrics['bertscore_f1']:.2f}"
    )
    return result


def stage_smoke(splits: dict, device: torch.device) -> None:
    print(f"=== Running 1-Epoch Smoke Benchmark on {device} ===")
    bpe = get_or_train_bpe(splits, vocab_size=4000)
    dataloaders = build_dataloaders(splits, bpe, batch_size=128, seed=42)
    for preset in MODEL_PRESETS:
        cfg = TrainConfig(
            exp_name=f"smoke_{preset}",
            preset_name=preset,
            seed=42,
            epochs=1,
            lr=1.5e-3,
            warmup_steps=50,
        )
        m = build_model(preset, vocab_size=bpe.vocab_size)
        p_info = count_parameters(m)
        summary = train_and_validate(
            model=m,
            dataloaders=dataloaders,
            tokenizer=bpe,
            cfg=cfg,
            device=device,
            ckpt_dir=CACHE_DIR / "smoke_ckpts",
        )
        print(
            f"[Smoke OK] {preset:26s} | params={p_info['total']:,} | "
            f"ep_time={summary['mean_epoch_sec']:.2f}s | val_BLEU4={summary['best_val_bleu4']:.2f}"
        )


def summarize_paired_seeds(records_by_model: dict[str, list[dict]]) -> dict:
    summary = {}
    for m_key, runs in records_by_model.items():
        metrics_keys = ["bleu1", "bleu2", "bleu4", "sacrebleu", "rouge_l", "bertscore_f1"]
        agg = {
            "preset_label": runs[0]["preset_label"],
            "parameters": runs[0]["train_summary"]["parameters"],
            "seeds": [r["train_summary"]["config"]["seed"] for r in runs],
            "per_seed_bleu4": [r["test_greedy"]["metrics"]["bleu4"] for r in runs],
            "mean_epoch_sec": round(float(np.mean([r["train_summary"]["mean_epoch_sec"] for r in runs])), 3),
            "total_train_sec": round(float(np.mean([r["train_summary"]["total_train_sec"] for r in runs])), 2),
            "mean_tokens_per_sec": round(
                float(np.mean([r["train_summary"]["mean_tokens_per_sec"] for r in runs])), 1
            ),
            "decode_ms_per_sent": round(
                float(np.mean([r["test_greedy"]["ms_per_sentence"] for r in runs])), 3
            ),
            "metrics_mean": {},
            "metrics_std": {},
        }
        for mk in metrics_keys:
            vals = np.array([r["test_greedy"]["metrics"][mk] for r in runs], dtype=np.float64)
            agg["metrics_mean"][mk] = round(float(vals.mean()), 2)
            agg["metrics_std"][mk] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 2)
        summary[m_key] = agg
    return summary


def stage_main(splits: dict, device: torch.device, epochs: int = 15) -> None:
    print(f"=== Stage MAIN: 3 Paired Seeds x Iso-Parameter Core Architectures ({epochs} epochs) ===")
    bpe = get_or_train_bpe(splits, vocab_size=4000)
    corpus_stats_bpe = compute_corpus_stats(splits, bpe)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "corpus_stats_bpe4000.json").open("w", encoding="utf-8") as f:
        json.dump(corpus_stats_bpe, f, indent=2, ensure_ascii=False)

    seeds = [42, 2026, 3407]
    core_specs = [
        ("m1_vanilla_gru", 2.0e-3, 80, 0.2, 1.0),
        ("m2_attn_gru", 2.0e-3, 80, 0.2, 0.85),
        ("m3_transformer_postln", 2.0e-3, 180, 0.1, 1.0),
        ("t2_transformer_modern", 2.0e-3, 180, 0.1, 1.0),
    ]

    records_by_model: dict[str, list[dict]] = {spec[0]: [] for spec in core_specs}
    for preset, lr, warmup, drop, tf_ratio in core_specs:
        for seed in seeds:
            cfg = TrainConfig(
                exp_name=f"main_{preset}_s{seed}",
                preset_name=preset,
                seed=seed,
                epochs=epochs,
                batch_size=256,
                lr=lr,
                warmup_steps=warmup,
                dropout=drop,
                label_smoothing=0.1,
                teacher_forcing_ratio=tf_ratio,
            )
            beam_k = 4 if (seed == 42 and preset in ("m2_attn_gru", "m3_transformer_postln", "t2_transformer_modern")) else 1
            res = run_single_experiment(cfg, splits, bpe, device, eval_beam_size=beam_k)
            records_by_model[preset].append(res)

    paired_summary = summarize_paired_seeds(records_by_model)
    with (RESULTS_DIR / "main_3seed_summary.json").open("w", encoding="utf-8") as f:
        json.dump(paired_summary, f, indent=2, ensure_ascii=False)
    print("[Saved] results/main_3seed_summary.json")


def stage_ablations(splits: dict, device: torch.device, epochs: int = 15) -> None:
    print("=== Stage ABLATIONS: Exp A (Tokenization), Exp B (Variants), Exp C (Hyperparams & Decoding) ===")
    bpe = get_or_train_bpe(splits, vocab_size=4000)

    # ---- Exp A: Word-level Tokenization vs Subword BPE-4000 ----
    word4k = get_or_train_word_tok(splits, max_vocab_size=4000)
    word8k = get_or_train_word_tok(splits, max_vocab_size=8000)
    stats_word4k = compute_corpus_stats(splits, word4k)
    stats_word8k = compute_corpus_stats(splits, word8k)
    with (RESULTS_DIR / "corpus_stats_word.json").open("w", encoding="utf-8") as f:
        json.dump({"word_4000": stats_word4k, "word_8000": stats_word8k}, f, indent=2, ensure_ascii=False)

    run_single_experiment(
        TrainConfig(
            exp_name="ablation_tok_word4000_m3_s42",
            preset_name="m3_transformer_postln",
            seed=42,
            epochs=epochs,
            batch_size=256,
            lr=2.0e-3,
            warmup_steps=180,
            dropout=0.1,
        ),
        splits,
        word4k,
        device,
    )
    run_single_experiment(
        TrainConfig(
            exp_name="ablation_tok_word8000_m3_s42",
            preset_name="m3_transformer_postln",
            seed=42,
            epochs=epochs,
            batch_size=256,
            lr=2.0e-3,
            warmup_steps=180,
            dropout=0.1,
        ),
        splits,
        word8k,
        device,
    )

    # ---- Exp B: RNN Cell Variant (LSTM vs GRU) & Transformer Modernization Ladder (T0 -> T1 -> T1.5 -> T2) ----
    run_single_experiment(
        TrainConfig(
            exp_name="ablation_var_m1b_vanilla_lstm_s42",
            preset_name="m1b_vanilla_lstm",
            seed=42,
            epochs=epochs,
            batch_size=256,
            lr=2.0e-3,
            warmup_steps=80,
            dropout=0.2,
            teacher_forcing_ratio=1.0,
        ),
        splits,
        bpe,
        device,
    )
    for preset in ("t1_transformer_preln_rms", "t15_transformer_rope"):
        run_single_experiment(
            TrainConfig(
                exp_name=f"ablation_var_{preset}_s42",
                preset_name=preset,
                seed=42,
                epochs=epochs,
                batch_size=256,
                lr=2.0e-3,
                warmup_steps=180,
                dropout=0.1,
            ),
            splits,
            bpe,
            device,
        )

    # High-LR short-warmup stability stress test: Post-LN (T0) vs Pre-RMSNorm (T1)
    for preset in ("m3_transformer_postln", "t1_transformer_preln_rms"):
        run_single_experiment(
            TrainConfig(
                exp_name=f"ablation_highlr_shortwarmup_{preset}_s42",
                preset_name=preset,
                seed=42,
                epochs=epochs,
                batch_size=256,
                lr=4.5e-3,
                warmup_steps=30,
                dropout=0.1,
            ),
            splits,
            bpe,
            device,
        )

    # ---- Exp C1: Learning Rate Interior-Optimum Sweep on T2 (seed 42) ----
    for lr_val, lr_tag in ((5e-4, "5e-4"), (1.0e-3, "1.0e-3"), (2.0e-3, "2.0e-3"), (4.0e-3, "4.0e-3")):
        if lr_tag == "2.0e-3":
            continue  # Covered by main_t2_transformer_modern_s42
        run_single_experiment(
            TrainConfig(
                exp_name=f"sweep_lr_{lr_tag}_t2_s42",
                preset_name="t2_transformer_modern",
                seed=42,
                epochs=epochs,
                batch_size=256,
                lr=lr_val,
                warmup_steps=180,
                dropout=0.1,
                label_smoothing=0.1,
            ),
            splits,
            bpe,
            device,
        )

    # ---- Exp C2: Label Smoothing Interior-Optimum Sweep on T2 (seed 42) ----
    for ls_val, ls_tag in ((0.0, "0.00"), (0.05, "0.05"), (0.10, "0.10"), (0.20, "0.20")):
        if ls_tag == "0.10":
            continue  # Covered by main_t2_transformer_modern_s42
        run_single_experiment(
            TrainConfig(
                exp_name=f"sweep_ls_{ls_tag}_t2_s42",
                preset_name="t2_transformer_modern",
                seed=42,
                epochs=epochs,
                batch_size=256,
                lr=2.0e-3,
                warmup_steps=180,
                dropout=0.1,
                label_smoothing=ls_val,
            ),
            splits,
            bpe,
            device,
        )

    # ---- Exp C3: RNN Exposure Bias / Teacher Forcing Sweep on M2 Attn-GRU (seed 42) ----
    for tf_val, tf_tag in ((0.3, "0.30"), (0.6, "0.60"), (0.85, "0.85"), (1.0, "1.00")):
        if tf_tag == "0.85":
            continue  # Covered by main_m2_attn_gru_s42
        run_single_experiment(
            TrainConfig(
                exp_name=f"sweep_tf_{tf_tag}_m2_s42",
                preset_name="m2_attn_gru",
                seed=42,
                epochs=epochs,
                batch_size=256,
                lr=2.0e-3,
                warmup_steps=80,
                dropout=0.2,
                teacher_forcing_ratio=tf_val,
            ),
            splits,
            bpe,
            device,
        )
    # Scheduled Sampling decay 1.0 -> 0.5
    run_single_experiment(
        TrainConfig(
            exp_name="sweep_tf_sched10to05_m2_s42",
            preset_name="m2_attn_gru",
            seed=42,
            epochs=epochs,
            batch_size=256,
            lr=2.0e-3,
            warmup_steps=80,
            dropout=0.2,
            teacher_forcing_ratio=1.0,
            scheduled_sampling=True,
            tf_end_ratio=0.5,
        ),
        splits,
        bpe,
        device,
    )

    # ---- Exp C4: Decoding Strategy (Beam Size x Length Penalty) & KV-Cache Latency Benchmark ----
    dec_out_path = RESULTS_DIR / "ablation_decoding_and_kvcache.json"
    if not dec_out_path.exists():
        dataloaders_val_test = build_dataloaders(splits, bpe, batch_size=64, eval_batch_size=64, seed=42)
        dataloaders_bs1 = build_dataloaders(splits, bpe, batch_size=1, eval_batch_size=1, seed=42)

        t2_model = build_model("t2_transformer_modern", vocab_size=bpe.vocab_size).to(device)
        t2_ckpt = CKPT_DIR / "main_t2_transformer_modern_s42_best.pt"
        t2_model.load_state_dict(torch.load(t2_ckpt, map_location=device, weights_only=True))
        t2_model.eval()

        beam_sweep = []
        for k in (1, 2, 4, 6, 8):
            val_dec = decode_dataset(
                t2_model, dataloaders_val_test["validation"], bpe, device=device, beam_size=k, length_penalty=0.6
            )
            test_dec = decode_dataset(
                t2_model, dataloaders_val_test["test"], bpe, device=device, beam_size=k, length_penalty=0.6
            )
            val_m = evaluate_all_metrics(val_dec["hypotheses"], val_dec["references"], include_bertscore=False)
            test_m = evaluate_all_metrics(
                test_dec["hypotheses"], test_dec["references"], include_bertscore=True, device=str(device)
            )
            avg_hyp_words = round(
                float(np.mean([len(simple_word_tokenize(h)) for h in test_dec["hypotheses"]])), 2
            )
            beam_sweep.append(
                {
                    "beam_size": k,
                    "length_penalty": 0.6,
                    "val_bleu4": val_m["bleu4"],
                    "test_metrics": test_m,
                    "ms_per_sentence": test_dec["ms_per_sentence"],
                    "avg_hyp_words": avg_hyp_words,
                }
            )

        alpha_sweep = []
        for alpha in (0.0, 0.3, 0.6, 1.0, 1.2):
            val_dec = decode_dataset(
                t2_model, dataloaders_val_test["validation"], bpe, device=device, beam_size=4, length_penalty=alpha
            )
            test_dec = decode_dataset(
                t2_model, dataloaders_val_test["test"], bpe, device=device, beam_size=4, length_penalty=alpha
            )
            val_m = evaluate_all_metrics(val_dec["hypotheses"], val_dec["references"], include_bertscore=False)
            test_m = evaluate_all_metrics(
                test_dec["hypotheses"], test_dec["references"], include_bertscore=False
            )
            avg_hyp_words = round(
                float(np.mean([len(simple_word_tokenize(h)) for h in test_dec["hypotheses"]])), 2
            )
            alpha_sweep.append(
                {
                    "beam_size": 4,
                    "length_penalty": alpha,
                    "val_bleu4": val_m["bleu4"],
                    "test_bleu4": test_m["bleu4"],
                    "avg_hyp_words": avg_hyp_words,
                }
            )

        # Single-sentence (batch=1) and batched (batch=64) inference latency benchmark:
        # M1 Vanilla-GRU vs M2 Attn-GRU vs T2 Naive (No KV-Cache) vs T2 (With KV-Cache)
        m1_model = build_model("m1_vanilla_gru", vocab_size=bpe.vocab_size).to(device)
        m1_model.load_state_dict(
            torch.load(CKPT_DIR / "main_m1_vanilla_gru_s42_best.pt", map_location=device, weights_only=True)
        )
        m2_model = build_model("m2_attn_gru", vocab_size=bpe.vocab_size).to(device)
        m2_model.load_state_dict(
            torch.load(CKPT_DIR / "main_m2_attn_gru_s42_best.pt", map_location=device, weights_only=True)
        )

        # Measure batch=1 latency on first 200 test sentences (after 10-sentence warmup)
        test_200_pairs = splits["test"][:200]
        from seq2seq.data import Seq2SeqDataset, collate_seq2seq
        from torch.utils.data import DataLoader

        dl_200_b1 = DataLoader(
            Seq2SeqDataset(test_200_pairs, bpe), batch_size=1, shuffle=False, collate_fn=collate_seq2seq
        )
        dl_1000_b64 = dataloaders_val_test["test"]

        def _bench_greedy(mdl, dl, kv: bool) -> float:
            # Warmup 3 batches
            it = iter(dl)
            for _ in range(3):
                b = next(it)
                greedy_decode_batch(mdl, b["src_ids"].to(device), b["src_lens"].to(device), use_kv_cache=kv)
            res = decode_dataset(mdl, dl, bpe, device=device, beam_size=1, use_kv_cache=kv)
            return res["ms_per_sentence"]

        latency_bench = {
            "m1_vanilla_gru": {
                "batch1_ms_per_sent": _bench_greedy(m1_model, dl_200_b1, True),
                "batch64_ms_per_sent": _bench_greedy(m1_model, dl_1000_b64, True),
            },
            "m2_attn_gru": {
                "batch1_ms_per_sent": _bench_greedy(m2_model, dl_200_b1, True),
                "batch64_ms_per_sent": _bench_greedy(m2_model, dl_1000_b64, True),
            },
            "t2_transformer_no_kvcache": {
                "batch1_ms_per_sent": _bench_greedy(t2_model, dl_200_b1, False),
                "batch64_ms_per_sent": _bench_greedy(t2_model, dl_1000_b64, False),
            },
            "t2_transformer_with_kvcache": {
                "batch1_ms_per_sent": _bench_greedy(t2_model, dl_200_b1, True),
                "batch64_ms_per_sent": _bench_greedy(t2_model, dl_1000_b64, True),
            },
        }

        with dec_out_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "beam_size_sweep": beam_sweep,
                    "length_penalty_sweep": alpha_sweep,
                    "latency_benchmark": latency_bench,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print("[Saved] results/ablation_decoding_and_kvcache.json")


def stage_diagnostics(splits: dict, device: torch.device) -> None:
    print("=== Stage DIAGNOSTICS: Gradient Sensitivity, 100-Sent Attention Masking, Length Buckets & Case Tracking ===")
    bpe = get_or_train_bpe(splits, vocab_size=4000)
    dataloaders = build_dataloaders(splits, bpe, batch_size=64, eval_batch_size=64, seed=42)

    loaded_models = {}
    ckpt_map = {
        "m1_vanilla_gru": "main_m1_vanilla_gru_s42_best.pt",
        "m1b_vanilla_lstm": "ablation_var_m1b_vanilla_lstm_s42_best.pt",
        "m2_attn_gru": "main_m2_attn_gru_s42_best.pt",
        "m3_transformer_postln": "main_m3_transformer_postln_s42_best.pt",
        "t2_transformer_modern": "main_t2_transformer_modern_s42_best.pt",
    }
    for preset, ckpt_name in ckpt_map.items():
        mdl = build_model(preset, vocab_size=bpe.vocab_size).to(device)
        ckpt = CKPT_DIR / ckpt_name
        mdl.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        mdl.eval()
        loaded_models[preset] = mdl

    # 1. Per-position source embedding gradient sensitivity
    grad_out_path = RESULTS_DIR / "diag_position_gradients.json"
    if not grad_out_path.exists():
        grad_res = {}
        for preset, mdl in loaded_models.items():
            grad_res[preset] = compute_position_gradient_sensitivity(
                mdl, dataloaders["test"], device=device, num_bins=10, min_content_len=10, max_batches=16
            )
            print(f"[Grad Sensitivity] {preset}: start/end ratio = {grad_res[preset]['start_to_end_ratio']}")
        with grad_out_path.open("w", encoding="utf-8") as f:
            json.dump(grad_res, f, indent=2, ensure_ascii=False)

    # 2. 100-sentence Cross-Attention Masking Faithfulness Control
    mask_out_path = RESULTS_DIR / "diag_attention_masking_100.json"
    if not mask_out_path.exists():
        mask_res = {}
        for preset in ("m2_attn_gru", "m3_transformer_postln", "t2_transformer_modern"):
            mask_res[preset] = run_attention_masking_audit(
                loaded_models[preset], splits["test"], bpe, device=device, num_sentences=100, seed=42
            )
            print(f"[Attn Masking 100] {preset} -> {mask_res[preset]['conditions']}")
        with mask_out_path.open("w", encoding="utf-8") as f:
            json.dump(mask_res, f, indent=2, ensure_ascii=False)

    # 3. Source-Length Bucket Analysis across models (including T2 + Beam-4)
    bucket_out_path = RESULTS_DIR / "diag_length_buckets.json"
    pred_dir = CACHE_DIR / "predictions"
    if not bucket_out_path.exists():
        hyps_map = {}
        sources_ref, refs_ref = None, None
        pred_file_map = {
            "m1_vanilla_gru": "main_m1_vanilla_gru_s42_test_preds.json",
            "m1b_vanilla_lstm": "ablation_var_m1b_vanilla_lstm_s42_test_preds.json",
            "m2_attn_gru": "main_m2_attn_gru_s42_test_preds.json",
            "m3_transformer_postln": "main_m3_transformer_postln_s42_test_preds.json",
            "t2_transformer_modern": "main_t2_transformer_modern_s42_test_preds.json",
        }
        for preset, p_fname in pred_file_map.items():
            with (pred_dir / p_fname).open("r", encoding="utf-8") as f:
                p_obj = json.load(f)
            sources_ref = p_obj["sources"]
            refs_ref = p_obj["references"]
            hyps_map[preset] = p_obj["greedy_hypotheses"]
            if preset == "t2_transformer_modern" and p_obj.get("beam_hypotheses"):
                hyps_map["t2_transformer_modern_beam4"] = p_obj["beam_hypotheses"]

        bucket_res = evaluate_length_buckets(
            sources=sources_ref,
            references=refs_ref,
            model_hypotheses=hyps_map,
            device=str(device),
        )
        with bucket_out_path.open("w", encoding="utf-8") as f:
            json.dump(bucket_res, f, indent=2, ensure_ascii=False)
        print("[Saved] results/diag_length_buckets.json")

    # 4. Cross-Attention Heatmaps & Qualitative Instance-Level Tracking Candidates
    cases_out_path = RESULTS_DIR / "diag_attention_and_cases.json"
    if not cases_out_path.exists():
        with (pred_dir / "main_m1_vanilla_gru_s42_test_preds.json").open("r", encoding="utf-8") as f:
            m1_p = json.load(f)
        with (pred_dir / "main_m2_attn_gru_s42_test_preds.json").open("r", encoding="utf-8") as f:
            m2_p = json.load(f)
        with (pred_dir / "main_m3_transformer_postln_s42_test_preds.json").open("r", encoding="utf-8") as f:
            m3_p = json.load(f)
        with (pred_dir / "main_t2_transformer_modern_s42_test_preds.json").open("r", encoding="utf-8") as f:
            t2_p = json.load(f)
        with (pred_dir / "ablation_tok_word4000_m3_s42_test_preds.json").open("r", encoding="utf-8") as f:
            w4k_p = json.load(f)

        from seq2seq.metrics import compute_lexical_metrics

        scored_cases = []
        for idx in range(len(m1_p["sources"])):
            src = m1_p["sources"][idx]
            ref = m1_p["references"][idx]
            s_words = len(simple_word_tokenize(src))
            b_m1 = compute_lexical_metrics([m1_p["greedy_hypotheses"][idx]], [ref])["bleu4"]
            b_m2 = compute_lexical_metrics([m2_p["greedy_hypotheses"][idx]], [ref])["bleu4"]
            b_m3 = compute_lexical_metrics([m3_p["greedy_hypotheses"][idx]], [ref])["bleu4"]
            b_t2b = compute_lexical_metrics(
                [(t2_p["beam_hypotheses"] or t2_p["greedy_hypotheses"])[idx]], [ref]
            )["bleu4"]
            b_w4k = compute_lexical_metrics([w4k_p["greedy_hypotheses"][idx]], [ref])["bleu4"]
            scored_cases.append(
                {
                    "test_idx": idx,
                    "src_words": s_words,
                    "src": src,
                    "ref": ref,
                    "m1_vanilla_gru": m1_p["greedy_hypotheses"][idx],
                    "m2_attn_gru": m2_p["greedy_hypotheses"][idx],
                    "m3_transformer_postln": m3_p["greedy_hypotheses"][idx],
                    "t2_beam4": (t2_p["beam_hypotheses"] or t2_p["greedy_hypotheses"])[idx],
                    "word4k_m3": w4k_p["greedy_hypotheses"][idx],
                    "bleu4_m1": b_m1,
                    "bleu4_m2": b_m2,
                    "bleu4_m3": b_m3,
                    "bleu4_t2b": b_t2b,
                    "bleu4_w4k": b_w4k,
                }
            )

        # Pick a representative medium-length German sentence with subordination/verb-reordering for attention heatmap
        long_gains = sorted(
            [c for c in scored_cases if 11 <= c["src_words"] <= 17],
            key=lambda x: (x["bleu4_t2b"] - x["bleu4_m1"]),
            reverse=True,
        )
        attn_target_src = long_gains[0]["src"] if long_gains else splits["test"][0].src
        attn_examples = {
            "target_case": long_gains[0] if long_gains else None,
            "m2_attn_gru": extract_attention_example(loaded_models["m2_attn_gru"], attn_target_src, bpe, device),
            "t2_transformer_modern": extract_attention_example(
                loaded_models["t2_transformer_modern"], attn_target_src, bpe, device
            ),
        }

        # Top progressive improvements (M1 < M2 < M3 <= T2+Beam) & Word-OOV vs BPE rescues & Residual Hard Cases
        progressive = sorted(
            [c for c in scored_cases if c["src_words"] >= 14 and c["bleu4_m1"] < c["bleu4_m2"] < c["bleu4_t2b"]],
            key=lambda x: x["bleu4_t2b"] - x["bleu4_m1"],
            reverse=True,
        )[:10]
        bpe_rescues = sorted(
            [c for c in scored_cases if c["bleu4_m3"] - c["bleu4_w4k"] >= 25.0],
            key=lambda x: x["bleu4_m3"] - x["bleu4_w4k"],
            reverse=True,
        )[:10]
        residual_failures = sorted(
            [c for c in scored_cases if c["bleu4_t2b"] < 20.0 and c["src_words"] >= 12],
            key=lambda x: x["bleu4_t2b"],
        )[:10]

        with cases_out_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "attention_heatmap_example": attn_examples,
                    "progressive_improvements": progressive,
                    "bpe_over_word_rescues": bpe_rescues,
                    "residual_hard_failures": residual_failures,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print("[Saved] results/diag_attention_and_cases.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lab 4 Seq2Seq full experimental matrix.")
    parser.add_argument(
        "--stage",
        choices=["smoke", "main", "ablations", "diagnostics", "all"],
        default="all",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"[Runner] Using device: {device}")
    splits = load_multi30k_splits(CACHE_DIR / "multi30k")

    t_start = time.perf_counter()
    if args.stage == "smoke":
        stage_smoke(splits, device)
    elif args.stage == "main":
        stage_main(splits, device, epochs=args.epochs)
    elif args.stage == "ablations":
        stage_ablations(splits, device, epochs=args.epochs)
    elif args.stage == "diagnostics":
        stage_diagnostics(splits, device)
    elif args.stage == "all":
        stage_main(splits, device, epochs=args.epochs)
        stage_ablations(splits, device, epochs=args.epochs)
        stage_diagnostics(splits, device)

    print(f"[Runner] Stage `{args.stage}` finished in {(time.perf_counter() - t_start)/60.0:.2f} min.")


if __name__ == "__main__":
    main()
