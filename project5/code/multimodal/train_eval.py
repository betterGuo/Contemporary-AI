"""Training loop, class-imbalance loss ablations, 5-fold CV ensemble, and test file writer."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from multimodal.data import (
    ID2LABEL,
    MultimodalSample,
    MultimodalSentimentDataset,
    make_collate_fn,
)
from multimodal.models.backbones import BACKBONE_COMBOS
from multimodal.models.fusion import MultimodalSentimentClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class ExpConfig:
    exp_name: str
    fusion_type: str = "cmgf"
    backbone_combo: str = "b3_twitter_clip"
    clean_mode: str = "hashtag_split"
    img_aug: str = "affect_geo"
    loss_type: str = "logit_adj"  # "ce" | "weighted_ce" | "logit_adj"
    logit_adj_tau: float = 0.55
    label_smoothing: float = 0.05
    modality_dropout: float = 0.15
    dropout: float = 0.2
    lr_backbone: float = 2e-5
    lr_head: float = 3e-4
    weight_decay: float = 1e-2
    epochs: int = 6
    batch_size: int = 32
    unfreeze_text_layers: int = 3
    unfreeze_vision_layers: int = 2
    aux_loss_weight: float = 0.25
    seed: int = 42


def build_loss_fn(
    train_samples: Sequence[MultimodalSample],
    loss_type: str,
    tau: float,
    label_smoothing: float,
    device: torch.device,
):
    counts = Counter(s.label_id for s in train_samples)
    total = sum(counts.values())
    priors = torch.tensor(
        [counts.get(c, 1) / float(total) for c in range(3)],
        dtype=torch.float32,
        device=device,
    )

    if loss_type == "ce":
        ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        return lambda logits, targets: ce(logits, targets)

    if loss_type == "weighted_ce":
        # Smooth inverse square-root frequency weights normalized to mean 1
        weights = (1.0 / priors.clamp(min=1e-6)).sqrt()
        weights = weights / weights.mean()
        ce = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
        return lambda logits, targets: ce(logits, targets)

    if loss_type == "logit_adj":
        # Menon et al. (ICLR 2021): shift training logits by +tau * log(pi_y)
        log_priors = (tau * priors.clamp(min=1e-6).log()).unsqueeze(0)
        ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        return lambda logits, targets: ce(logits + log_priors, targets)

    raise ValueError(f"Unknown loss_type: {loss_type}")


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict:
    acc = 100.0 * float(accuracy_score(y_true, y_pred))
    macro_f1 = 100.0 * float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = 100.0 * float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec, rec, f1s, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    return {
        "accuracy": round(acc, 2),
        "macro_f1": round(macro_f1, 2),
        "weighted_f1": round(weighted_f1, 2),
        "f1_negative": round(100.0 * float(f1s[0]), 2),
        "f1_neutral": round(100.0 * float(f1s[1]), 2),
        "f1_positive": round(100.0 * float(f1s[2]), 2),
        "recall_neutral": round(100.0 * float(rec[1]), 2),
        "precision_neutral": round(100.0 * float(prec[1]), 2),
        "confusion_matrix": cm,
    }


@torch.no_grad()
def evaluate_model(
    model: MultimodalSentimentClassifier,
    dataloader: DataLoader,
    device: torch.device,
    ablate_modality: str = "none",
) -> dict:
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    all_guids = []
    weak_flags = []
    vis_weights = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch["pixel_values"].to(device)

        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            ablate_modality=ablate_modality,
        )
        probs = F.softmax(out["logits"], dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1).tolist()

        all_probs.append(probs)
        all_preds.extend(preds)
        all_labels.extend(batch["labels"].tolist())
        all_guids.extend(batch["guids"])
        weak_flags.extend(batch["is_weak_text"])
        if "modality_weights" in out:
            vis_weights.extend(out["modality_weights"][:, 1].cpu().tolist())

    probs_arr = np.concatenate(all_probs, axis=0)
    has_labels = all(y >= 0 for y in all_labels)
    metrics = compute_classification_metrics(all_labels, all_preds) if has_labels else {}

    if has_labels:
        weak_idx = [i for i, flag in enumerate(weak_flags) if flag]
        if weak_idx:
            metrics["weak_text_subset"] = compute_classification_metrics(
                [all_labels[i] for i in weak_idx],
                [all_preds[i] for i in weak_idx],
            )
            metrics["weak_text_count"] = len(weak_idx)

    if vis_weights:
        metrics["mean_visual_gate_weight"] = round(float(np.mean(vis_weights)), 4)

    return {
        "metrics": metrics,
        "guids": all_guids,
        "labels": all_labels,
        "preds": all_preds,
        "probs": probs_arr,
    }


def train_single_model(
    cfg: ExpConfig,
    train_samples: Sequence[MultimodalSample],
    val_samples: Sequence[MultimodalSample],
    tokenizer,
    device: torch.device,
    ckpt_dir: Path,
    evaluate_missing_modality: bool = True,
) -> tuple[dict, np.ndarray]:
    """Train one model configuration, select best epoch on validation, and return summary + val probs."""
    set_seed(cfg.seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vision_norm = BACKBONE_COMBOS[cfg.backbone_combo]["vision_norm"]

    train_ds = MultimodalSentimentDataset(
        train_samples,
        tokenizer=tokenizer,
        clean_mode=cfg.clean_mode,
        img_aug=cfg.img_aug,
        vision_norm=vision_norm,
    )
    val_ds = MultimodalSentimentDataset(
        val_samples,
        tokenizer=tokenizer,
        clean_mode=cfg.clean_mode,
        img_aug="none",
        vision_norm=vision_norm,
    )
    collate_fn = make_collate_fn(tokenizer)
    gen = torch.Generator()
    gen.manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn, generator=gen
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size * 2, shuffle=False, collate_fn=collate_fn
    )

    model = MultimodalSentimentClassifier(
        fusion_type=cfg.fusion_type,
        backbone_combo=cfg.backbone_combo,
        dropout=cfg.dropout,
        modality_dropout=cfg.modality_dropout,
        unfreeze_text_layers=cfg.unfreeze_text_layers,
        unfreeze_vision_layers=cfg.unfreeze_vision_layers,
    ).to(device)

    trainable_bb = model.backbone_parameters()
    trainable_hd = model.head_parameters()
    param_groups = []
    if trainable_bb:
        param_groups.append({"params": trainable_bb, "lr": cfg.lr_backbone})
    if trainable_hd:
        param_groups.append({"params": trainable_hd, "lr": cfg.lr_head})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    total_steps = max(1, cfg.epochs * len(train_loader))
    warmup_steps = max(1, int(0.10 * total_steps))

    def _lr_lambda(step: int) -> float:
        s = step + 1
        if s <= warmup_steps:
            return float(s) / float(warmup_steps)
        prog = (s - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    loss_fn = build_loss_fn(
        train_samples,
        loss_type=cfg.loss_type,
        tau=cfg.logit_adj_tau,
        label_smoothing=cfg.label_smoothing,
        device=device,
    )

    best_score = -1.0
    best_epoch = 0
    best_metrics = {}
    best_probs = None
    best_ckpt = ckpt_dir / f"{cfg.exp_name}_best.pt"
    history = []
    total_sec = 0.0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        running_loss = 0.0
        n_examples = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values)
            loss = loss_fn(out["logits"], labels)
            if cfg.aux_loss_weight > 0.0 and "aux_text_logits" in out and "aux_vis_logits" in out:
                aux_loss = 0.5 * (
                    loss_fn(out["aux_text_logits"], labels) + loss_fn(out["aux_vis_logits"], labels)
                )
                loss = loss + cfg.aux_loss_weight * aux_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            bsz = labels.size(0)
            running_loss += float(loss.item()) * bsz
            n_examples += bsz

        if device.type == "mps":
            torch.mps.synchronize()
        ep_sec = time.perf_counter() - t0
        total_sec += ep_sec

        val_res = evaluate_model(model, val_loader, device=device, ablate_modality="none")
        vm = val_res["metrics"]
        # Balanced selection criterion valuing both Macro-F1 (minority neutral sensitive) and Accuracy
        sel_score = vm["macro_f1"] + 0.5 * vm["accuracy"]

        rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_examples), 4),
            "val_accuracy": vm["accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "val_f1_neutral": vm["f1_neutral"],
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(rec)
        print(
            f"[{cfg.exp_name}] Ep {epoch:02d}/{cfg.epochs:02d} | loss={rec['train_loss']:.4f} | "
            f"val_Acc={vm['accuracy']:.2f}% | val_MacroF1={vm['macro_f1']:.2f}% "
            f"(NeuF1={vm['f1_neutral']:.2f}%) | {ep_sec:.1f}s"
        )

        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            best_metrics = vm
            best_probs = val_res["probs"]
            torch.save(model.state_dict(), best_ckpt)

    # Reload best validation checkpoint
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    missing_modality_eval = {}
    if evaluate_missing_modality and cfg.fusion_type not in ("text_only", "image_only"):
        only_txt = evaluate_model(model, val_loader, device=device, ablate_modality="keep_text")
        only_img = evaluate_model(model, val_loader, device=device, ablate_modality="keep_image")
        missing_modality_eval = {
            "input_text_only": only_txt["metrics"],
            "input_image_only": only_img["metrics"],
        }

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    summary = {
        "config": asdict(cfg),
        "total_params": n_total,
        "trainable_params": n_trainable,
        "best_epoch": best_epoch,
        "total_train_sec": round(total_sec, 2),
        "best_val_metrics": best_metrics,
        "missing_modality_ablation": missing_modality_eval,
        "history": history,
        "best_ckpt_path": str(best_ckpt),
    }
    return summary, best_probs


def write_and_verify_test_predictions(
    template_test_file: Path,
    output_test_file: Path,
    guid_to_pred_id: dict[str, int],
) -> dict:
    """Write `test_without_label.txt` replacing `null` with predicted label and strictly audit format."""
    raw_lines = template_test_file.read_text(encoding="utf-8").splitlines()
    assert raw_lines[0].strip() == "guid,tag", f"Unexpected header: {raw_lines[0]}"

    out_lines = ["guid,tag"]
    pred_counter: Counter[str] = Counter()
    for line in raw_lines[1:]:
        line = line.strip()
        if not line:
            continue
        guid, old_tag = line.split(",")
        assert old_tag == "null", f"Expected null placeholder, got {old_tag}"
        if guid not in guid_to_pred_id:
            raise KeyError(f"Missing prediction for test guid={guid}")
        label_str = ID2LABEL[int(guid_to_pred_id[guid])]
        assert label_str in ("positive", "neutral", "negative")
        out_lines.append(f"{guid},{label_str}")
        pred_counter[label_str] += 1

    output_test_file.parent.mkdir(parents=True, exist_ok=True)
    output_test_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    # Re-read and verify contract byte-for-byte
    verify_lines = output_test_file.read_text(encoding="utf-8").splitlines()
    assert len(verify_lines) == 512, f"Expected 512 lines, got {len(verify_lines)}"
    assert verify_lines[0] == "guid,tag"
    for orig, new in zip(raw_lines[1:], verify_lines[1:]):
        g_orig = orig.split(",")[0]
        g_new, tag_new = new.split(",")
        assert g_orig == g_new, f"GUID order mismatch: {g_orig} != {g_new}"
        assert tag_new in {"positive", "neutral", "negative"}, f"Invalid tag: {tag_new}"

    return {
        "output_file": str(output_test_file),
        "total_lines": len(verify_lines),
        "num_predictions": len(verify_lines) - 1,
        "predicted_class_distribution": dict(pred_counter),
        "predicted_class_pct": {
            k: round(100.0 * v / (len(verify_lines) - 1), 2) for k, v in pred_counter.items()
        },
        "contract_verified": True,
    }
