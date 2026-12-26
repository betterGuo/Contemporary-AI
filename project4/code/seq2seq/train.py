"""Unified deterministic training, validation selection, and throughput profiling loop."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn

from seq2seq.data import PAD_ID
from seq2seq.decoding import decode_dataset
from seq2seq.metrics import compute_lexical_metrics
from seq2seq.models.factory import count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    exp_name: str
    preset_name: str
    seed: int = 42
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 300
    clip_grad: float = 1.0
    label_smoothing: float = 0.1
    dropout: float | None = None
    teacher_forcing_ratio: float = 1.0
    scheduled_sampling: bool = False
    tf_end_ratio: float = 0.5


def build_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1):
    def _lr_lambda(current_step: int) -> float:
        step = max(1, current_step + 1)
        if warmup_steps > 0 and step <= warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return _lr_lambda


@torch.no_grad()
def evaluate_loss(model: nn.Module, dataloader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in dataloader:
        src_ids = batch["src_ids"].to(device)
        src_lens = batch["src_lens"].to(device)
        trg_ids = batch["trg_ids"].to(device)
        logits, _ = model(src_ids, trg_ids, src_lens=src_lens, teacher_forcing_ratio=1.0)
        targets = trg_ids[:, 1:].contiguous()
        non_pad = int(targets.ne(PAD_ID).sum().item())
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        total_loss += float(loss.item()) * non_pad
        total_tokens += non_pad
    return total_loss / max(1, total_tokens)


def train_and_validate(
    model: nn.Module,
    dataloaders: dict,
    tokenizer,
    cfg: TrainConfig,
    device: torch.device,
    ckpt_dir: Path,
) -> dict:
    """Train model, select best checkpoint strictly on validation BLEU-4, and save history."""
    set_seed(cfg.seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    param_info = count_parameters(model)

    train_criterion = nn.CrossEntropyLoss(
        ignore_index=PAD_ID, label_smoothing=cfg.label_smoothing
    )
    # Unsmoothed cross-entropy for clean perplexity comparison across label-smoothing runs
    eval_ce_criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.0)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=cfg.weight_decay,
    )
    total_steps = cfg.epochs * len(dataloaders["train"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(cfg.warmup_steps, total_steps),
    )

    best_val_bleu4 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_ckpt_path = ckpt_dir / f"{cfg.exp_name}_best.pt"
    history: list[dict] = []
    total_train_sec = 0.0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if cfg.scheduled_sampling and cfg.epochs > 1:
            frac = (epoch - 1) / float(cfg.epochs - 1)
            cur_tf = cfg.teacher_forcing_ratio + frac * (cfg.tf_end_ratio - cfg.teacher_forcing_ratio)
        else:
            cur_tf = cfg.teacher_forcing_ratio

        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()

        running_loss = 0.0
        running_tokens = 0
        grad_norms: list[float] = []

        for batch in dataloaders["train"]:
            src_ids = batch["src_ids"].to(device)
            src_lens = batch["src_lens"].to(device)
            trg_ids = batch["trg_ids"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(
                src_ids,
                trg_ids,
                src_lens=src_lens,
                teacher_forcing_ratio=cur_tf,
            )
            targets = trg_ids[:, 1:].contiguous()
            n_tok = int(targets.ne(PAD_ID).sum().item())
            loss = train_criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()

            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad).item())
            grad_norms.append(gnorm)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item()) * n_tok
            running_tokens += n_tok

        if device.type == "mps":
            torch.mps.synchronize()
        epoch_sec = time.perf_counter() - t0
        total_train_sec += epoch_sec

        train_loss = running_loss / max(1, running_tokens)
        val_loss = evaluate_loss(model, dataloaders["validation"], eval_ce_criterion, device)
        val_ppl = math.exp(min(20.0, val_loss))

        sparse_val_decode = cfg.exp_name.startswith(("ablation_", "sweep_"))
        should_decode_val = (not sparse_val_decode) or (
            epoch in {1, 5, 8, 10} or epoch >= max(1, cfg.epochs - 3)
        )
        if should_decode_val:
            val_dec = decode_dataset(
                model,
                dataloaders["validation"],
                tokenizer,
                device=device,
                beam_size=1,
                use_kv_cache=True,
            )
            val_lex = compute_lexical_metrics(val_dec["hypotheses"], val_dec["references"])
            val_bleu4 = val_lex["bleu4"]
            val_rouge = val_lex["rouge_l"]
        else:
            val_bleu4 = -1.0
            val_rouge = -1.0

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_ce_loss": round(val_loss, 4),
            "val_ppl": round(val_ppl, 2),
            "val_bleu4": val_bleu4,
            "val_rouge_l": val_rouge,
            "epoch_time_sec": round(epoch_sec, 3),
            "tokens_per_sec": round(running_tokens / max(1e-6, epoch_sec), 1),
            "grad_norm_mean": round(float(np.mean(grad_norms)), 4),
            "grad_norm_p95": round(float(np.percentile(grad_norms, 95)), 4),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "teacher_forcing_ratio": round(cur_tf, 3),
        }
        history.append(rec)
        print(
            f"[{cfg.exp_name}] Ep {epoch:02d}/{cfg.epochs:02d} | "
            f"train_loss={rec['train_loss']:.4f} | val_ce={rec['val_ce_loss']:.4f} (PPL {rec['val_ppl']:.2f}) | "
            f"val_BLEU4={val_bleu4:.2f} | {rec['epoch_time_sec']:.2f}s ({rec['tokens_per_sec']:.0f} tok/s)"
        )

        is_better = (val_bleu4 > best_val_bleu4) or (
            abs(val_bleu4 - best_val_bleu4) < 1e-6 and val_loss < best_val_loss
        )
        if is_better:
            best_val_bleu4 = val_bleu4
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt_path)

    # Reload best validation checkpoint for downstream evaluation
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))

    summary = {
        "config": asdict(cfg),
        "parameters": param_info,
        "best_epoch": best_epoch,
        "best_val_bleu4": best_val_bleu4,
        "best_val_ce_loss": round(best_val_loss, 4),
        "best_val_ppl": round(math.exp(min(20.0, best_val_loss)), 2),
        "total_train_sec": round(total_train_sec, 2),
        "mean_epoch_sec": round(total_train_sec / max(1, cfg.epochs), 3),
        "mean_tokens_per_sec": round(
            float(np.mean([h["tokens_per_sec"] for h in history])), 1
        ),
        "best_ckpt_path": str(best_ckpt_path),
        "history": history,
    }
    with (ckpt_dir / f"{cfg.exp_name}_train_log.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary
