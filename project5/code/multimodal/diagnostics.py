"""Mechanistic diagnostics, 100-image patch occlusion audit, and gate counterfactuals for Lab 5.

Implements:
1. Late-Fusion weight lambda in [0, 1] two-sided interpolation sweep.
2. 100-image 25% spatial patch occlusion causal check (Top-12 high-attention patches vs
   Bottom-12 low-attention patches vs Random-12 patches, identical 12/49 = 24.5% area).
3. Modality Reliability Gate counterfactual stress test (`Original` vs `Gaussian Blur` vs
   `Mismatched Shuffled Image`), comparing CMGF-Net against static Early Concat.
4. Cross-modal disambiguation & instance-level error tracking export.
"""

from __future__ import annotations

import random
from typing import Sequence
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF

from multimodal.data import (
    ID2LABEL,
    MultimodalSample,
    MultimodalSentimentDataset,
    make_collate_fn,
)
from multimodal.models.backbones import BACKBONE_COMBOS
from multimodal.models.fusion import MultimodalSentimentClassifier
from multimodal.train_eval import compute_classification_metrics


def run_late_fusion_alpha_sweep(
    text_probs: np.ndarray,
    img_probs: np.ndarray,
    y_true: Sequence[int],
) -> list[dict]:
    """Sweep decision-level fusion weight lambda in [0.0, 1.0] to demonstrate interior optimum."""
    results = []
    for lam in (0.0, 0.20, 0.35, 0.50, 0.60, 0.75, 0.90, 1.00):
        blended = lam * text_probs + (1.0 - lam) * img_probs
        preds = blended.argmax(axis=-1).tolist()
        m = compute_classification_metrics(y_true, preds)
        results.append(
            {
                "lambda_text": lam,
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "f1_neutral": m["f1_neutral"],
            }
        )
    return results


def _mask_image_patches(pixel_values: torch.Tensor, patch_indices: list[int], grid: int = 7) -> torch.Tensor:
    """Zero out (mean-fill in normalized space) specified 32x32 patches on a [1, 3, 224, 224] image."""
    masked = pixel_values.clone()
    patch_sz = masked.size(-1) // grid  # 32
    for idx in patch_indices:
        r = idx // grid
        c = idx % grid
        masked[:, :, r * patch_sz : (r + 1) * patch_sz, c * patch_sz : (c + 1) * patch_sz] = 0.0
    return masked


def compute_multimodal_patch_gradcam(
    model: MultimodalSentimentClassifier,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pixel_values: torch.Tensor,
) -> tuple[dict, torch.Tensor]:
    """Compute multimodal-conditioned 7x7 spatial Patch Grad-CAM on penultimate ViT tokens.

    Hooks `layers[-2]` spatial tokens (which feed all 49 patches into the final self-attention
    pooling and cross-modal attention) and computes `ReLU(sum_d (d logit_{y*} / d h_{p,d}) * h_{p,d})`.
    """
    model.eval()
    acts: dict[str, torch.Tensor] = {}

    def _fwd_hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.requires_grad:
            h.retain_grad()
            acts["h"] = h

    target_layer = model.vision_backbone.encoder.encoder.layers[-2]
    handle = target_layer.register_forward_hook(_fwd_hook)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values)
            probs = F.softmax(out["logits"][0], dim=-1).detach()
            y_hat = int(probs.argmax().item())
            out["logits"][0, y_hat].backward()

            h = acts["h"][0, 1:, :].detach()
            g = acts["h"].grad[0, 1:, :].detach()
            cam = F.relu((g * h).sum(dim=-1))
            if float(cam.sum().item()) < 1e-8:
                cam = (g.abs() * h.abs()).sum(dim=-1)
            cam = cam / cam.sum().clamp(min=1e-8)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    detached_out = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    return detached_out, cam


def run_patch_occlusion_audit(
    model: MultimodalSentimentClassifier,
    val_samples: Sequence[MultimodalSample],
    tokenizer,
    device: torch.device,
    clean_mode: str = "hashtag_split",
    num_images: int = 100,
    num_occlude_patches: int = 12,  # 12 / 49 = 24.5% (~25% area, matching Lab 3 Review Case A!)
    seed: int = 42,
) -> dict:
    """Quantitative 24.5%-area occlusion check on CMGF-Net's 7x7 spatial Patch Grad-CAM maps."""
    model.eval()
    rng = random.Random(seed)
    vision_norm = BACKBONE_COMBOS[model.backbone_combo]["vision_norm"]

    ds = MultimodalSentimentDataset(
        val_samples, tokenizer=tokenizer, clean_mode=clean_mode, img_aug="none", vision_norm=vision_norm
    )
    collate_fn = make_collate_fn(tokenizer)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    chosen = indices[:num_images]

    vis_stream_drops = {"high_attn": [], "low_attn": [], "random": []}
    full_fusion_drops = {"high_attn": [], "low_attn": [], "random": []}

    for idx in chosen:
        batch = collate_fn([ds[idx]])
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch["pixel_values"].to(device)

        out_orig, patch_cam = compute_multimodal_patch_gradcam(
            model, input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values
        )

        probs_full_orig = F.softmax(out_orig["logits"][0], dim=-1)
        y_full = int(probs_full_orig.argmax().item())
        p_full_0 = float(probs_full_orig[y_full].item())

        probs_vis_orig = F.softmax(out_orig["aux_vis_logits"][0], dim=-1)
        y_vis = int(probs_vis_orig.argmax().item())
        p_vis_0 = float(probs_vis_orig[y_vis].item())

        sorted_patches = torch.argsort(patch_cam, descending=True).cpu().tolist()
        hi_idx = sorted_patches[:num_occlude_patches]
        lo_idx = sorted_patches[-num_occlude_patches:]
        rand_idx = rng.sample(list(range(49)), num_occlude_patches)

        with torch.no_grad():
            for cond, p_idxs in (("high_attn", hi_idx), ("low_attn", lo_idx), ("random", rand_idx)):
                occ_img = _mask_image_patches(pixel_values, p_idxs, grid=7)
                out_occ = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=occ_img)

                p_full_new = float(F.softmax(out_occ["logits"][0], dim=-1)[y_full].item())
                p_vis_new = float(F.softmax(out_occ["aux_vis_logits"][0], dim=-1)[y_vis].item())

                full_fusion_drops[cond].append(100.0 * (p_full_0 - p_full_new))
                vis_stream_drops[cond].append(100.0 * (p_vis_0 - p_vis_new))

    summary = {
        "num_images": len(chosen),
        "occluded_area_pct": round(100.0 * num_occlude_patches / 49.0, 1),
        "visual_stream_prob_drop_pct": {},
        "multimodal_prob_drop_pct": {},
    }
    for cond in ("high_attn", "low_attn", "random"):
        v_arr = np.array(vis_stream_drops[cond], dtype=np.float64)
        f_arr = np.array(full_fusion_drops[cond], dtype=np.float64)
        summary["visual_stream_prob_drop_pct"][cond] = {
            "mean": round(float(v_arr.mean()), 2),
            "std": round(float(v_arr.std(ddof=1)), 2),
        }
        summary["multimodal_prob_drop_pct"][cond] = {
            "mean": round(float(f_arr.mean()), 2),
            "std": round(float(f_arr.std(ddof=1)), 2),
        }
    return summary


@torch.no_grad()
def run_gate_counterfactual_audit(
    cmgf_model: MultimodalSentimentClassifier,
    concat_model: MultimodalSentimentClassifier,
    val_samples: Sequence[MultimodalSample],
    tokenizer,
    device: torch.device,
    clean_mode: str = "hashtag_split",
    seed: int = 42,
) -> dict:
    """Test how CMGF-Net's visual reliability gate responds to Image Blur and Image Mismatch."""
    cmgf_model.eval()
    concat_model.eval()
    vision_norm = BACKBONE_COMBOS[cmgf_model.backbone_combo]["vision_norm"]

    ds = MultimodalSentimentDataset(
        val_samples, tokenizer=tokenizer, clean_mode=clean_mode, img_aug="none", vision_norm=vision_norm
    )
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=make_collate_fn(tokenizer))

    # Build deterministic cross-class index permutation for mismatched image counterfactual
    rng = np.random.default_rng(seed)

    regimes = {
        "clean_paired": {"cmgf_preds": [], "concat_preds": [], "vis_gates": []},
        "gaussian_blur": {"cmgf_preds": [], "concat_preds": [], "vis_gates": []},
        "shuffled_mismatch": {"cmgf_preds": [], "concat_preds": [], "vis_gates": []},
    }
    y_true = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pix = batch["pixel_values"].to(device)
        y_true.extend(batch["labels"].tolist())

        # 1. Clean paired
        out_c = cmgf_model(input_ids, attention_mask, pix)
        out_e = concat_model(input_ids, attention_mask, pix)
        regimes["clean_paired"]["cmgf_preds"].extend(out_c["logits"].argmax(dim=-1).cpu().tolist())
        regimes["clean_paired"]["concat_preds"].extend(out_e["logits"].argmax(dim=-1).cpu().tolist())
        regimes["clean_paired"]["vis_gates"].extend(out_c["modality_weights"][:, 1].cpu().tolist())

        # 2. Heavy Gaussian blur (kernel=23, sigma=8.0)
        blurred = TF.gaussian_blur(pix, kernel_size=[23, 23], sigma=[8.0, 8.0])
        out_cb = cmgf_model(input_ids, attention_mask, blurred)
        out_eb = concat_model(input_ids, attention_mask, blurred)
        regimes["gaussian_blur"]["cmgf_preds"].extend(out_cb["logits"].argmax(dim=-1).cpu().tolist())
        regimes["gaussian_blur"]["concat_preds"].extend(out_eb["logits"].argmax(dim=-1).cpu().tolist())
        regimes["gaussian_blur"]["vis_gates"].extend(out_cb["modality_weights"][:, 1].cpu().tolist())

        # 3. Shuffled mismatched image within batch (shift by half-batch)
        shift = max(1, pix.size(0) // 2)
        mismatched = torch.roll(pix, shifts=shift, dims=0)
        out_cm = cmgf_model(input_ids, attention_mask, mismatched)
        out_em = concat_model(input_ids, attention_mask, mismatched)
        regimes["shuffled_mismatch"]["cmgf_preds"].extend(out_cm["logits"].argmax(dim=-1).cpu().tolist())
        regimes["shuffled_mismatch"]["concat_preds"].extend(out_em["logits"].argmax(dim=-1).cpu().tolist())
        regimes["shuffled_mismatch"]["vis_gates"].extend(out_cm["modality_weights"][:, 1].cpu().tolist())

    summary = {}
    for r_name, data in regimes.items():
        g_arr = np.array(data["vis_gates"], dtype=np.float64)
        summary[r_name] = {
            "cmgf": compute_classification_metrics(y_true, data["cmgf_preds"]),
            "early_concat": compute_classification_metrics(y_true, data["concat_preds"]),
            "visual_gate_mean": round(float(g_arr.mean()), 4),
            "visual_gate_std": round(float(g_arr.std(ddof=1)), 4),
            "visual_gate_q25_q50_q75": [
                round(float(np.percentile(g_arr, q)), 4) for q in (25, 50, 75)
            ],
        }
    return summary
