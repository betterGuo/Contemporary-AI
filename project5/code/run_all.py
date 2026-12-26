"""Master reproducible orchestrator for Lab 5 Multimodal Sentiment Analysis.

Stages:
  --stage main              Axis 1 (6 fusion mechanisms x 3 paired seeds {42, 2026, 3407}) +
                            Axis 2 (3 vision-language backbone alignment pairs)
  --stage ablations         Iter 1 (4 text cleaning rules + 3 visual augmentations),
                            Iter 2 (3 imbalance losses + full-unfreeze bug reproduction +
                            two-sided interior-optimum sweeps on Modality Dropout, LR, Late-lambda)
  --stage cv_and_diag       5-Fold Stratified CV Ensemble (4,000 OOF + 34 same-text cross-image
                            conflict disambiguation + final 511 `test_without_label.txt` export),
                            100-image 25% patch occlusion causal audit, and gate counterfactuals
  --stage all               Run main -> ablations -> cv_and_diag sequentially (resumable!)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from multimodal.data import (
    ID2LABEL,
    MultimodalSentimentDataset,
    clean_tweet_text,
    load_project5_samples,
    make_collate_fn,
    make_stratified_kfold,
    make_stratified_split,
)
from PIL import Image
from multimodal.diagnostics import (
    compute_multimodal_patch_gradcam,
    run_gate_counterfactual_audit,
    run_late_fusion_alpha_sweep,
    run_patch_occlusion_audit,
)
from multimodal.models.backbones import BACKBONE_COMBOS, load_text_tokenizer
from multimodal.models.fusion import MultimodalSentimentClassifier
from multimodal.train_eval import (
    ExpConfig,
    compute_classification_metrics,
    evaluate_model,
    train_single_model,
    write_and_verify_test_predictions,
)


def _resolve_lab5_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "project5" / "train.txt").exists():
            return p
    return here.parents[2]


LAB5_ROOT = _resolve_lab5_root()
PROJECT5_DIR = LAB5_ROOT / "project5"
CACHE_DIR = LAB5_ROOT / ".cache_local"
RESULTS_DIR = LAB5_ROOT / "results"
REPO_DIR = Path(__file__).resolve().parents[1]
CKPT_DIR = CACHE_DIR / "checkpoints"
PROB_DIR = CACHE_DIR / "probs"


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_or_load_exp(
    cfg: ExpConfig,
    tr_split: list,
    va_split: list,
    tokenizers_cache: dict,
    device: torch.device,
    force: bool = False,
) -> tuple[dict, np.ndarray]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PROB_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"{cfg.exp_name}.json"
    prob_path = PROB_DIR / f"{cfg.exp_name}_val_probs.npy"

    if json_path.exists() and prob_path.exists() and not force:
        print(f"[Skip/Cached] {cfg.exp_name}")
        return json.loads(json_path.read_text(encoding="utf-8")), np.load(prob_path)

    if cfg.backbone_combo not in tokenizers_cache:
        tokenizers_cache[cfg.backbone_combo] = load_text_tokenizer(cfg.backbone_combo)
    tok = tokenizers_cache[cfg.backbone_combo]

    summary, val_probs = train_single_model(
        cfg=cfg,
        train_samples=tr_split,
        val_samples=va_split,
        tokenizer=tok,
        device=device,
        ckpt_dir=CKPT_DIR,
    )
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(prob_path, val_probs)
    return summary, val_probs


def _aggregate_3seeds(runs: list[dict]) -> dict:
    keys = ["accuracy", "macro_f1", "weighted_f1", "f1_negative", "f1_neutral", "f1_positive"]
    out = {
        "seeds": [r["config"]["seed"] for r in runs],
        "trainable_params": runs[0]["trainable_params"],
        "total_params": runs[0]["total_params"],
        "mean_train_sec": round(float(np.mean([r["total_train_sec"] for r in runs])), 2),
        "per_seed_macro_f1": [r["best_val_metrics"]["macro_f1"] for r in runs],
        "per_seed_accuracy": [r["best_val_metrics"]["accuracy"] for r in runs],
        "mean": {},
        "std": {},
    }
    for k in keys:
        arr = np.array([r["best_val_metrics"][k] for r in runs], dtype=np.float64)
        out["mean"][k] = round(float(arr.mean()), 2)
        out["std"][k] = round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 2)

    # Aggregate weak-text subset & missing-modality ablations if present
    if "weak_text_subset" in runs[0]["best_val_metrics"]:
        w_acc = np.array([r["best_val_metrics"]["weak_text_subset"]["accuracy"] for r in runs])
        w_f1 = np.array([r["best_val_metrics"]["weak_text_subset"]["macro_f1"] for r in runs])
        out["weak_text_mean"] = {
            "count": runs[0]["best_val_metrics"]["weak_text_count"],
            "accuracy": round(float(w_acc.mean()), 2),
            "macro_f1": round(float(w_f1.mean()), 2),
        }

    if runs[0].get("missing_modality_ablation"):
        mm = {}
        for mode_k in ("input_text_only", "input_image_only"):
            acc_a = np.array([r["missing_modality_ablation"][mode_k]["accuracy"] for r in runs])
            f1_a = np.array([r["missing_modality_ablation"][mode_k]["macro_f1"] for r in runs])
            mm[mode_k] = {
                "accuracy_mean": round(float(acc_a.mean()), 2),
                "accuracy_std": round(float(acc_a.std(ddof=1)) if len(acc_a) > 1 else 0.0, 2),
                "macro_f1_mean": round(float(f1_a.mean()), 2),
                "macro_f1_std": round(float(f1_a.std(ddof=1)) if len(f1_a) > 1 else 0.0, 2),
            }
        out["missing_modality_3seed"] = mm
    return out


def stage_main(train_all: list, tokenizers_cache: dict, device: torch.device, epochs: int = 5) -> None:
    print("=== Stage MAIN: Axis 1 (6 Fusions x 3 Paired Seeds) & Axis 2 (3 Backbone Pairs) ===")
    tr_split, va_split = make_stratified_split(train_all, val_ratio=0.2, seed=42)
    seeds = [42, 2026, 3407]
    fusion_types = ["text_only", "image_only", "late_fusion", "early_concat", "gmu", "cmgf"]

    by_fusion: dict[str, list[dict]] = {ft: [] for ft in fusion_types}
    probs_s42: dict[str, np.ndarray] = {}

    for ft in fusion_types:
        for s in seeds:
            mdrop = 0.15 if ft == "cmgf" else 0.0
            aux_w = 0.25 if ft == "cmgf" else 0.0
            cfg = ExpConfig(
                exp_name=f"main_{ft}_s{s}",
                fusion_type=ft,
                backbone_combo="b3_twitter_clip",
                clean_mode="hashtag_split",
                img_aug="affect_geo",
                loss_type="logit_adj",
                modality_dropout=mdrop,
                aux_loss_weight=aux_w,
                epochs=epochs,
                seed=s,
            )
            res, probs = run_or_load_exp(cfg, tr_split, va_split, tokenizers_cache, device)
            by_fusion[ft].append(res)
            if s == 42:
                probs_s42[ft] = probs

    # Post-hoc Late Fusion lambda sweep combining u1_text_only_s42 and u2_image_only_s42
    y_val = [s.label_id for s in va_split]
    late_sweep = run_late_fusion_alpha_sweep(probs_s42["text_only"], probs_s42["image_only"], y_val)

    # Axis 2: Backbone alignment comparison (seed 42, fixed CMGF fusion & training protocol)
    backbone_runs = {"b3_twitter_clip": by_fusion["cmgf"][0]}
    for b_combo in ("b1_roberta_resnet50", "b2_clip_native"):
        cfg_b = ExpConfig(
            exp_name=f"backbone_{b_combo}_cmgf_s42",
            fusion_type="cmgf",
            backbone_combo=b_combo,
            clean_mode="hashtag_split",
            img_aug="affect_geo",
            loss_type="logit_adj",
            modality_dropout=0.15,
            aux_loss_weight=0.25,
            epochs=epochs,
            seed=42,
        )
        res_b, _ = run_or_load_exp(cfg_b, tr_split, va_split, tokenizers_cache, device)
        backbone_runs[b_combo] = res_b

    summary_main = {
        "fusion_3seed_summary": {ft: _aggregate_3seeds(runs) for ft, runs in by_fusion.items()},
        "late_fusion_lambda_sweep_s42": late_sweep,
        "backbone_alignment_s42": {
            bk: {
                "label": BACKBONE_COMBOS[bk]["label"],
                "trainable_params": r["trainable_params"],
                "total_params": r["total_params"],
                "total_train_sec": r["total_train_sec"],
                "best_val_metrics": r["best_val_metrics"],
                "missing_modality_ablation": r["missing_modality_ablation"],
            }
            for bk, r in backbone_runs.items()
        },
    }
    (RESULTS_DIR / "main_fusion_and_backbone_summary.json").write_text(
        json.dumps(summary_main, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[Saved] results/main_fusion_and_backbone_summary.json")


def stage_ablations(train_all: list, tokenizers_cache: dict, device: torch.device, epochs: int = 5) -> None:
    print("=== Stage ABLATIONS: Preprocessing, Visual Aug, Imbalance Losses, Bug Repro & Interior Sweeps ===")
    tr_split, va_split = make_stratified_split(train_all, val_ratio=0.2, seed=42)

    # 1. Text cleaning 4-way split ablation (hashtag_split already cached as main_cmgf_s42)
    for cmode in ("raw", "norm", "overclean"):
        run_or_load_exp(
            ExpConfig(
                exp_name=f"ablation_clean_{cmode}_cmgf_s42",
                fusion_type="cmgf",
                clean_mode=cmode,
                epochs=epochs,
                seed=42,
            ),
            tr_split,
            va_split,
            tokenizers_cache,
            device,
        )

    # 2. Image augmentation 3-way ablation (affect_geo already cached as main_cmgf_s42; also check image_only)
    for aug_mode in ("none", "heavy_color"):
        run_or_load_exp(
            ExpConfig(
                exp_name=f"ablation_imgaug_{aug_mode}_cmgf_s42",
                fusion_type="cmgf",
                img_aug=aug_mode,
                epochs=epochs,
                seed=42,
            ),
            tr_split,
            va_split,
            tokenizers_cache,
            device,
        )
        run_or_load_exp(
            ExpConfig(
                exp_name=f"ablation_imgaug_{aug_mode}_imgonly_s42",
                fusion_type="image_only",
                img_aug=aug_mode,
                modality_dropout=0.0,
                aux_loss_weight=0.0,
                epochs=epochs,
                seed=42,
            ),
            tr_split,
            va_split,
            tokenizers_cache,
            device,
        )

    # 3. Class-Imbalance Loss ablation (`ce`, `weighted_ce` vs `logit_adj`) + Neutral rescue tracking
    for ltype in ("ce", "weighted_ce"):
        run_or_load_exp(
            ExpConfig(
                exp_name=f"ablation_loss_{ltype}_cmgf_s42",
                fusion_type="cmgf",
                loss_type=ltype,
                epochs=epochs,
                seed=42,
            ),
            tr_split,
            va_split,
            tokenizers_cache,
            device,
        )

    # 4. Bug #2 quantitative proof: Full unfreeze with uniform single high LR = 3e-4 (pretrained drift!)
    run_or_load_exp(
        ExpConfig(
            exp_name="bug_repro_full_unfreeze_single_lr_s42",
            fusion_type="cmgf",
            unfreeze_text_layers=-1,
            unfreeze_vision_layers=-1,
            lr_backbone=3e-4,
            lr_head=3e-4,
            epochs=epochs,
            seed=42,
        ),
        tr_split,
        va_split,
        tokenizers_cache,
        device,
    )

    # 5. Two-sided interior-optimum sweeps:
    # (a) Modality Dropout p_mdrop in {0.00, 0.15 [main], 0.30, 0.50}
    for md_val, md_tag in ((0.00, "0.00"), (0.30, "0.30"), (0.50, "0.50")):
        run_or_load_exp(
            ExpConfig(
                exp_name=f"sweep_mdrop_{md_tag}_cmgf_s42",
                fusion_type="cmgf",
                modality_dropout=md_val,
                epochs=epochs,
                seed=42,
            ),
            tr_split,
            va_split,
            tokenizers_cache,
            device,
        )

    # (b) Backbone learning rate lr_backbone in {1e-6, 5e-6, 2e-5 [main], 6e-5, 2e-4}
    for lr_val, lr_tag in ((1e-6, "1e-6"), (5e-6, "5e-6"), (6e-5, "6e-5"), (2e-4, "2e-4")):
        run_or_load_exp(
            ExpConfig(
                exp_name=f"sweep_lrbb_{lr_tag}_cmgf_s42",
                fusion_type="cmgf",
                lr_backbone=lr_val,
                epochs=epochs,
                seed=42,
            ),
            tr_split,
            va_split,
            tokenizers_cache,
            device,
        )


def stage_cv_and_diagnostics(
    train_all: list,
    test_all: list,
    eda_summary: dict,
    tokenizers_cache: dict,
    device: torch.device,
    epochs: int = 5,
) -> None:
    print("=== Stage CV & DIAGNOSTICS: 5-Fold Ensemble, 34-Group Disambiguation, 100-Img Occlusion & Gate Stress ===")
    if "b3_twitter_clip" not in tokenizers_cache:
        tokenizers_cache["b3_twitter_clip"] = load_text_tokenizer("b3_twitter_clip")
    tok = tokenizers_cache["b3_twitter_clip"]

    tr_split, va_split = make_stratified_split(train_all, val_ratio=0.2, seed=42)

    # Load best trained s42 CMGF-Net and Early-Concat checkpoints for mechanistic audits
    cmgf_model = MultimodalSentimentClassifier(fusion_type="cmgf", backbone_combo="b3_twitter_clip").to(device)
    cmgf_model.load_state_dict(
        torch.load(CKPT_DIR / "main_cmgf_s42_best.pt", map_location=device, weights_only=True)
    )
    concat_model = MultimodalSentimentClassifier(
        fusion_type="early_concat", backbone_combo="b3_twitter_clip"
    ).to(device)
    concat_model.load_state_dict(
        torch.load(CKPT_DIR / "main_early_concat_s42_best.pt", map_location=device, weights_only=True)
    )

    # 1. 100-image 25% spatial patch occlusion causal check
    occ_path = RESULTS_DIR / "diag_patch_occlusion_100.json"
    if not occ_path.exists():
        occ_res = run_patch_occlusion_audit(cmgf_model, va_split, tok, device=device, num_images=100, seed=42)
        occ_path.write_text(json.dumps(occ_res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[Saved] results/diag_patch_occlusion_100.json:", occ_res)

    # 2. Modality Reliability Gate counterfactual stress test (Clean vs Blur vs Mismatch)
    gate_path = RESULTS_DIR / "diag_gate_counterfactuals.json"
    if not gate_path.exists():
        gate_res = run_gate_counterfactual_audit(cmgf_model, concat_model, va_split, tok, device=device)
        gate_path.write_text(json.dumps(gate_res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[Saved] results/diag_gate_counterfactuals.json")

    # 3. 5-Fold Stratified Cross-Validation for CMGF-Net & Text-Only:
    #    - Evaluates 100% leakage-free Out-of-Fold (OOF) accuracy/Macro-F1 across all 4,000 samples
    #    - Evaluates OOF disambiguation accuracy on ALL 34 identical-text different-label conflict groups!
    #    - Ensembles 5-fold CMGF-Net test probabilities to generate `repo_github/test_without_label.txt`!
    cv_summary_path = RESULTS_DIR / "cv5_ensemble_and_conflict_audit.json"
    if not cv_summary_path.exists():
        folds = make_stratified_kfold(train_all, n_splits=5, seed=42)
        guid_to_global_idx = {s.guid: i for i, s in enumerate(train_all)}

        oof_probs_cmgf = np.zeros((len(train_all), 3), dtype=np.float64)
        oof_probs_text = np.zeros((len(train_all), 3), dtype=np.float64)
        test_probs_folds = []

        test_ds = MultimodalSentimentDataset(
            test_all, tokenizer=tok, clean_mode="hashtag_split", img_aug="none", vision_norm="clip"
        )
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=make_collate_fn(tok))

        fold_metrics_cmgf = []
        fold_metrics_text = []

        for fold_idx, (f_tr, f_va) in enumerate(folds):
            # CMGF fold
            cfg_f_cmgf = ExpConfig(
                exp_name=f"cv5_cmgf_fold{fold_idx}",
                fusion_type="cmgf",
                epochs=epochs,
                seed=42 + fold_idx,
            )
            sum_c, probs_c = run_or_load_exp(cfg_f_cmgf, f_tr, f_va, tokenizers_cache, device)
            fold_metrics_cmgf.append(sum_c["best_val_metrics"])
            for local_i, sample in enumerate(f_va):
                oof_probs_cmgf[guid_to_global_idx[sample.guid]] = probs_c[local_i]

            # Predict on blind test set using best fold checkpoint
            fold_mdl = MultimodalSentimentClassifier(fusion_type="cmgf", backbone_combo="b3_twitter_clip").to(device)
            fold_mdl.load_state_dict(
                torch.load(CKPT_DIR / f"cv5_cmgf_fold{fold_idx}_best.pt", map_location=device, weights_only=True)
            )
            t_eval = evaluate_model(fold_mdl, test_loader, device=device)
            test_probs_folds.append(t_eval["probs"])

            # Text-Only fold (for fair OOF comparison on the 34 same-text cross-image conflict pairs!)
            cfg_f_txt = ExpConfig(
                exp_name=f"cv5_text_only_fold{fold_idx}",
                fusion_type="text_only",
                modality_dropout=0.0,
                aux_loss_weight=0.0,
                epochs=epochs,
                seed=42 + fold_idx,
            )
            sum_t, probs_t = run_or_load_exp(cfg_f_txt, f_tr, f_va, tokenizers_cache, device)
            fold_metrics_text.append(sum_t["best_val_metrics"])
            for local_i, sample in enumerate(f_va):
                oof_probs_text[guid_to_global_idx[sample.guid]] = probs_t[local_i]

        y_all = [s.label_id for s in train_all]
        oof_preds_cmgf = oof_probs_cmgf.argmax(axis=-1).tolist()
        oof_preds_text = oof_probs_text.argmax(axis=-1).tolist()

        conflict_idx = [i for i, s in enumerate(train_all) if s.is_same_text_conflict]
        weak_idx = [i for i, s in enumerate(train_all) if s.is_weak_text]

        # Decompose 34 duplicate-text conflict groups into:
        # (a) 9 True Same-Text Different-Image Disambiguation Groups (pixel L1 >= 3.0, n=30)
        # (b) 25 Pixel-Identical Duplicate Retweet Label-Noise Groups (pixel L1 < 3.0, n=50)
        by_raw_txt = defaultdict(list)
        for i in conflict_idx:
            by_raw_txt[train_all[i].raw_text].append(i)

        true_diff_img_idx = []
        identical_img_noise_idx = []
        num_diff_img_groups = 0
        num_same_img_groups = 0
        for rtxt, idxs in by_raw_txt.items():
            thumbs = [
                np.asarray(
                    Image.open(train_all[i].image_path).convert("RGB").resize((64, 64)),
                    dtype=np.float32,
                )
                for i in idxs
            ]
            max_l1 = max(float(np.abs(thumbs[0] - t).mean()) for t in thumbs[1:])
            if max_l1 < 3.0:
                identical_img_noise_idx.extend(idxs)
                num_same_img_groups += 1
            else:
                true_diff_img_idx.extend(idxs)
                num_diff_img_groups += 1

        # High-text-entropy ambiguous subset (normalized predictive entropy >= 0.75)
        ent_text = -(
            oof_probs_text * np.log(np.clip(oof_probs_text, 1e-8, 1.0))
        ).sum(axis=-1) / np.log(3.0)
        ambig_text_idx = np.where(ent_text >= 0.75)[0].tolist()

        # Export Concrete Disambiguated Conflict Pair Examples (where Text-Only fails & CMGF gets ALL right!)
        disambiguated_pairs = []
        for rtxt, idxs in by_raw_txt.items():
            cmgf_all_right = all(oof_preds_cmgf[i] == y_all[i] for i in idxs)
            txt_right_cnt = sum(1 for i in idxs if oof_preds_text[i] == y_all[i])
            if cmgf_all_right and txt_right_cnt < len(idxs):
                disambiguated_pairs.append(
                    {
                        "raw_text": rtxt,
                        "cleaned_text": clean_tweet_text(rtxt, "hashtag_split"),
                        "items": [
                            {
                                "guid": train_all[i].guid,
                                "true_label": ID2LABEL[y_all[i]],
                                "text_only_oof_pred": ID2LABEL[oof_preds_text[i]],
                                "cmgf_oof_pred": ID2LABEL[oof_preds_cmgf[i]],
                                "cmgf_probs": [round(float(x), 3) for x in oof_probs_cmgf[i]],
                            }
                            for i in idxs
                        ],
                    }
                )

        # Write 5-Fold Probability-Averaged Ensemble Predictions to `repo_github/test_without_label.txt`
        ens_test_probs = np.mean(np.stack(test_probs_folds, axis=0), axis=0)
        ens_test_preds = ens_test_probs.argmax(axis=-1).tolist()
        guid_to_pred = {test_all[i].guid: ens_test_preds[i] for i in range(len(test_all))}

        test_audit = write_and_verify_test_predictions(
            template_test_file=PROJECT5_DIR / "test_without_label.txt",
            output_test_file=REPO_DIR / "test_without_label.txt",
            guid_to_pred_id=guid_to_pred,
        )

        # Also track Neutral rescue count between Standard CE and Logit-Adjusted CMGF on 800-val split
        ce_probs = np.load(PROB_DIR / "ablation_loss_ce_cmgf_s42_val_probs.npy")
        la_probs = np.load(PROB_DIR / "main_cmgf_s42_val_probs.npy")
        ce_preds = ce_probs.argmax(axis=-1).tolist()
        la_preds = la_probs.argmax(axis=-1).tolist()
        y_va = [s.label_id for s in va_split]
        neu_indices = [i for i, y in enumerate(y_va) if y == 1]
        ce_neu_correct = sum(1 for i in neu_indices if ce_preds[i] == 1)
        la_neu_correct = sum(1 for i in neu_indices if la_preds[i] == 1)
        rescued_neutral = sum(1 for i in neu_indices if ce_preds[i] != 1 and la_preds[i] == 1)

        cv_summary = {
            "eda_summary": eda_summary,
            "cmgf_5fold_oof_full_4000": compute_classification_metrics(y_all, oof_preds_cmgf),
            "text_only_5fold_oof_full_4000": compute_classification_metrics(y_all, oof_preds_text),
            "cmgf_5fold_mean_val": {
                "accuracy": round(float(np.mean([m["accuracy"] for m in fold_metrics_cmgf])), 2),
                "accuracy_std": round(float(np.std([m["accuracy"] for m in fold_metrics_cmgf], ddof=1)), 2),
                "macro_f1": round(float(np.mean([m["macro_f1"] for m in fold_metrics_cmgf])), 2),
                "macro_f1_std": round(float(np.std([m["macro_f1"] for m in fold_metrics_cmgf], ddof=1)), 2),
            },
            "true_diff_image_conflict_subset_oof": {
                "num_samples": len(true_diff_img_idx),
                "num_groups": num_diff_img_groups,
                "text_only": compute_classification_metrics(
                    [y_all[i] for i in true_diff_img_idx], [oof_preds_text[i] for i in true_diff_img_idx]
                ),
                "cmgf": compute_classification_metrics(
                    [y_all[i] for i in true_diff_img_idx], [oof_preds_cmgf[i] for i in true_diff_img_idx]
                ),
            },
            "identical_image_label_noise_subset_oof": {
                "num_samples": len(identical_img_noise_idx),
                "num_groups": num_same_img_groups,
                "text_only": compute_classification_metrics(
                    [y_all[i] for i in identical_img_noise_idx],
                    [oof_preds_text[i] for i in identical_img_noise_idx],
                ),
                "cmgf": compute_classification_metrics(
                    [y_all[i] for i in identical_img_noise_idx],
                    [oof_preds_cmgf[i] for i in identical_img_noise_idx],
                ),
            },
            "high_text_entropy_ambiguous_subset_oof": {
                "num_samples": len(ambig_text_idx),
                "text_only": compute_classification_metrics(
                    [y_all[i] for i in ambig_text_idx], [oof_preds_text[i] for i in ambig_text_idx]
                ),
                "cmgf": compute_classification_metrics(
                    [y_all[i] for i in ambig_text_idx], [oof_preds_cmgf[i] for i in ambig_text_idx]
                ),
            },
            "same_text_conflict_subset_oof": {
                "num_samples": len(conflict_idx),
                "num_groups": len(by_raw_txt),
                "text_only": compute_classification_metrics(
                    [y_all[i] for i in conflict_idx], [oof_preds_text[i] for i in conflict_idx]
                ),
                "cmgf": compute_classification_metrics(
                    [y_all[i] for i in conflict_idx], [oof_preds_cmgf[i] for i in conflict_idx]
                ),
                "fully_disambiguated_group_examples": disambiguated_pairs[:8],
            },
            "weak_text_subset_oof_4000": {
                "num_samples": len(weak_idx),
                "text_only": compute_classification_metrics(
                    [y_all[i] for i in weak_idx], [oof_preds_text[i] for i in weak_idx]
                ),
                "cmgf": compute_classification_metrics(
                    [y_all[i] for i in weak_idx], [oof_preds_cmgf[i] for i in weak_idx]
                ),
            },
            "neutral_minority_tracking_val800": {
                "total_val_neutral": len(neu_indices),
                "ce_neutral_correct": ce_neu_correct,
                "logit_adj_neutral_correct": la_neu_correct,
                "newly_rescued_neutral_samples": rescued_neutral,
            },
            "test_submission_audit": test_audit,
        }
        cv_summary_path.write_text(json.dumps(cv_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[Saved] results/cv5_ensemble_and_conflict_audit.json")

    # 4. Export patch attention heatmaps & qualitative error / disambiguation cases for Figure 4 & Table 5
    heatmap_out_path = RESULTS_DIR / "diag_heatmaps_and_badcases.json"
    if not heatmap_out_path.exists():
        val_ds = MultimodalSentimentDataset(
            va_split, tokenizer=tok, clean_mode="hashtag_split", img_aug="none", vision_norm="clip"
        )
        collate_fn = make_collate_fn(tok)
        txt_probs_s42 = np.load(PROB_DIR / "main_text_only_s42_val_probs.npy")
        img_probs_s42 = np.load(PROB_DIR / "main_image_only_s42_val_probs.npy")
        cmgf_probs_s42 = np.load(PROB_DIR / "main_cmgf_s42_val_probs.npy")

        rescued_by_vision = []
        residual_bad_cases = []
        cmgf_model.eval()

        for idx, s in enumerate(va_split):
            t_pred = int(txt_probs_s42[idx].argmax())
            v_pred = int(img_probs_s42[idx].argmax())
            c_pred = int(cmgf_probs_s42[idx].argmax())
            c_conf = float(cmgf_probs_s42[idx, c_pred])

            if c_pred == s.label_id and t_pred != s.label_id and len(rescued_by_vision) < 12:
                b = collate_fn([val_ds[idx]])
                out, patch_cam = compute_multimodal_patch_gradcam(
                    cmgf_model,
                    b["input_ids"].to(device),
                    b["attention_mask"].to(device),
                    b["pixel_values"].to(device),
                )
                rescued_by_vision.append(
                    {
                        "guid": s.guid,
                        "raw_text": s.raw_text,
                        "cleaned_text": val_ds.cleaned_texts[idx],
                        "true_label": s.label_str,
                        "text_only_pred": ID2LABEL[t_pred],
                        "image_only_pred": ID2LABEL[v_pred],
                        "cmgf_pred": ID2LABEL[c_pred],
                        "cmgf_conf": round(c_conf, 3),
                        "visual_gate_weight": round(float(out["modality_weights"][0, 1].item()), 4),
                        "patch_attn_7x7": patch_cam.reshape(7, 7).cpu().numpy().round(4).tolist(),
                    }
                )
            elif c_pred != s.label_id and c_conf >= 0.65 and len(residual_bad_cases) < 12:
                residual_bad_cases.append(
                    {
                        "guid": s.guid,
                        "raw_text": s.raw_text,
                        "cleaned_text": val_ds.cleaned_texts[idx],
                        "true_label": s.label_str,
                        "text_only_pred": ID2LABEL[t_pred],
                        "image_only_pred": ID2LABEL[v_pred],
                        "cmgf_pred": ID2LABEL[c_pred],
                        "cmgf_conf": round(c_conf, 3),
                    }
                )

        heatmap_out_path.write_text(
            json.dumps(
                {
                    "vision_rescued_cases_with_7x7_attn": rescued_by_vision,
                    "high_confidence_residual_bad_cases": residual_bad_cases,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("[Saved] results/diag_heatmaps_and_badcases.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lab 5 Multimodal Sentiment experimental suite.")
    parser.add_argument(
        "--stage",
        choices=["main", "ablations", "cv_and_diag", "all"],
        default="all",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"[Lab 5 Runner] Selected device: {device}")
    train_all, test_all, eda_summary = load_project5_samples(PROJECT5_DIR)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "eda_summary.json").write_text(
        json.dumps(eda_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    tokenizers_cache = {}
    t0 = time.perf_counter()

    if args.stage == "main":
        stage_main(train_all, tokenizers_cache, device, epochs=args.epochs)
    elif args.stage == "ablations":
        stage_ablations(train_all, tokenizers_cache, device, epochs=args.epochs)
    elif args.stage == "cv_and_diag":
        stage_cv_and_diagnostics(train_all, test_all, eda_summary, tokenizers_cache, device, epochs=args.epochs)
    elif args.stage == "all":
        stage_main(train_all, tokenizers_cache, device, epochs=args.epochs)
        stage_ablations(train_all, tokenizers_cache, device, epochs=args.epochs)
        stage_cv_and_diagnostics(train_all, test_all, eda_summary, tokenizers_cache, device, epochs=args.epochs)

    print(f"[Lab 5 Runner] Stage `{args.stage}` finished in {(time.perf_counter() - t0)/60.0:.2f} min.")


if __name__ == "__main__":
    main()
