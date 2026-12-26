"""Controlled Unimodal and Multimodal Fusion Architectures for Sentiment Analysis.

All 6 fusion modes share the exact same Backbone Wrappers, projection dimension (`d_model=256`),
and training loop so architectural comparisons strictly isolate the fusion mechanism:
  1. `text_only`    : Pure text classifier
  2. `image_only`   : Pure visual classifier
  3. `late_fusion`  : Independent text & visual logits combined via learned/tunable weight lambda
  4. `early_concat` : Feature-level concatenation `[z_t; z_v] -> LayerNorm -> MLP`
  5. `gmu`          : Gated Multimodal Unit (Arevalo et al., 2017)
  6. `cmgf`         : Proposed Cross-Modal Token-Patch Attention + Uncertainty-Aware Reliability
                      Gated Fusion Network with Modality Dropout (`CMGF-Net`)
"""

from __future__ import annotations

import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from multimodal.models.backbones import (
    BACKBONE_COMBOS,
    TextBackboneWrapper,
    VisionBackboneWrapper,
)


class TokenToPatchCrossAttention(nn.Module):
    """Multi-head cross-attention querying 7x7 visual patches from text tokens."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        text_seq: torch.Tensor,
        text_mask: torch.Tensor,
        patch_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            text_seq: [B, L, D]
            text_mask: [B, L] (1 = valid token, 0 = pad)
            patch_seq: [B, P, D] (P = 49 patches)
        Returns:
            grounded_summary: [B, D] masked mean over visually grounded text tokens
            patch_attn_map: [B, P] aggregated spatial patch importance summing to 1
        """
        bsz, q_len, _ = text_seq.shape
        p_len = patch_seq.size(1)

        q = self.q_proj(text_seq).reshape(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
        k = self.k_proj(patch_seq).reshape(bsz, p_len, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.v_proj(patch_seq).reshape(bsz, p_len, self.n_heads, self.head_dim).transpose(1, 2).contiguous()

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L, P]
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(self.drop(attn), v)  # [B, H, L, D_h]
        ctx = ctx.transpose(1, 2).contiguous().reshape(bsz, q_len, self.d_model)
        grounded_tokens = self.norm(text_seq + self.drop(self.o_proj(ctx)))

        mask_f = text_mask.unsqueeze(-1).to(grounded_tokens.dtype)
        grounded_summary = (grounded_tokens * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        # Aggregate attention over heads and valid text tokens -> [B, P]
        head_mean_attn = attn.mean(dim=1)  # [B, L, P]
        masked_patch_attn = (head_mean_attn * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        masked_patch_attn = masked_patch_attn / masked_patch_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return grounded_summary, masked_patch_attn


class MultimodalSentimentClassifier(nn.Module):
    """Unified wrapper supporting unimodal baselines and 4 controlled multimodal fusion mechanisms."""

    def __init__(
        self,
        fusion_type: str = "cmgf",
        backbone_combo: str = "b3_twitter_clip",
        d_model: int = 256,
        dropout: float = 0.2,
        modality_dropout: float = 0.15,
        unfreeze_text_layers: int = 3,
        unfreeze_vision_layers: int = 2,
        late_alpha: float = 0.75,
        num_classes: int = 3,
    ):
        super().__init__()
        valid_fusions = {"text_only", "image_only", "late_fusion", "early_concat", "gmu", "cmgf"}
        if fusion_type not in valid_fusions:
            raise ValueError(f"Unknown fusion_type {fusion_type}; choose from {valid_fusions}")
        if backbone_combo not in BACKBONE_COMBOS:
            raise ValueError(f"Unknown backbone_combo {backbone_combo}")

        self.fusion_type = fusion_type
        self.backbone_combo = backbone_combo
        self.d_model = d_model
        self.modality_dropout = modality_dropout
        self.late_alpha = late_alpha
        self.num_classes = num_classes

        b_cfg = BACKBONE_COMBOS[backbone_combo]
        self.use_text = fusion_type != "image_only"
        self.use_vision = fusion_type != "text_only"

        if self.use_text:
            self.text_backbone = TextBackboneWrapper(
                b_cfg["text_type"], b_cfg["text_id"], unfreeze_layers=unfreeze_text_layers
            )
            self.text_seq_proj = nn.Sequential(
                nn.Linear(self.text_backbone.out_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.text_pool_proj = nn.Sequential(
                nn.Linear(self.text_backbone.out_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.text_backbone = None

        if self.use_vision:
            self.vision_backbone = VisionBackboneWrapper(
                b_cfg["vision_type"], b_cfg["vision_id"], unfreeze_layers=unfreeze_vision_layers
            )
            self.vis_patch_proj = nn.Sequential(
                nn.Linear(self.vision_backbone.out_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.vis_pool_proj = nn.Sequential(
                nn.Linear(self.vision_backbone.out_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.vision_backbone = None

        # Fusion-specific heads
        if fusion_type in ("text_only", "image_only"):
            self.classifier = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, num_classes),
            )
        elif fusion_type == "late_fusion":
            self.text_head = nn.Linear(d_model, num_classes)
            self.vis_head = nn.Linear(d_model, num_classes)
        elif fusion_type == "early_concat":
            self.classifier = nn.Sequential(
                nn.LayerNorm(2 * d_model),
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, num_classes),
            )
        elif fusion_type == "gmu":
            self.w_t = nn.Linear(d_model, d_model)
            self.w_v = nn.Linear(d_model, d_model)
            self.w_gate = nn.Linear(2 * d_model, d_model)
            self.classifier = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
                nn.Linear(d_model, num_classes),
            )
        elif fusion_type == "cmgf":
            self.cross_attn = TokenToPatchCrossAttention(d_model=d_model, n_heads=4, dropout=dropout)
            self.aux_text_head = nn.Linear(d_model, num_classes)
            self.aux_vis_head = nn.Linear(d_model, num_classes)
            # Uncertainty, confidence, agreement & spatial-focus aware reliability gate -> [w_t, w_v]
            self.reliability_gate = nn.Sequential(
                nn.Linear(2 * d_model + 6, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 2),
            )
            self.vis_fusion_proj = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            # Fine-grained cross-modal token-patch interaction residual head
            self.cross_classifier = nn.Sequential(
                nn.LayerNorm(3 * d_model),
                nn.Dropout(dropout),
                nn.Linear(3 * d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, num_classes),
            )
            self.res_scale = nn.Parameter(torch.tensor(0.30))

    def backbone_parameters(self) -> list[nn.Parameter]:
        params = []
        if self.text_backbone is not None:
            params.extend([p for p in self.text_backbone.parameters() if p.requires_grad])
        if self.vision_backbone is not None:
            params.extend([p for p in self.vision_backbone.parameters() if p.requires_grad])
        return params

    def head_parameters(self) -> list[nn.Parameter]:
        bb_ids = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in bb_ids]

    @staticmethod
    def _normalized_entropy(logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1).clamp(min=1e-8)
        ent = -(probs * probs.log()).sum(dim=-1, keepdim=True)
        return ent / math.log(logits.size(-1))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        ablate_modality: str = "none",
    ) -> dict:
        """
        Args:
            ablate_modality:
              - "none"       : Standard forward (applies random Modality Dropout if `self.training`)
              - "keep_text"  : Single-modality evaluation feeding ONLY text into the trained model
              - "keep_image" : Single-modality evaluation feeding ONLY image into the trained model
        """
        if ablate_modality not in ("none", "keep_text", "keep_image"):
            raise ValueError(f"Invalid ablate_modality: {ablate_modality}")

        if self.fusion_type == "text_only":
            _, t_pool = self.text_backbone(input_ids, attention_mask)
            z_t = self.text_pool_proj(t_pool)
            return {"logits": self.classifier(z_t)}

        if self.fusion_type == "image_only":
            _, v_pool = self.vision_backbone(pixel_values)
            z_v = self.vis_pool_proj(v_pool)
            return {"logits": self.classifier(z_v)}

        # Extract dual-stream features
        t_seq_raw, t_pool_raw = self.text_backbone(input_ids, attention_mask)
        v_patch_raw, v_pool_raw = self.vision_backbone(pixel_values)

        z_t_seq = self.text_seq_proj(t_seq_raw)
        z_t = self.text_pool_proj(t_pool_raw)
        z_v_patch = self.vis_patch_proj(v_patch_raw)
        z_v = self.vis_pool_proj(v_pool_raw)

        # Proposed CMGF-Net: Residual Cross-Modal Token-Patch Attention & Uncertainty-Gated Fusion
        if self.fusion_type == "cmgf":
            aux_lt = self.aux_text_head(z_t)
            aux_lv = self.aux_vis_head(z_v)

            if ablate_modality == "keep_text":
                patch_attn = torch.full(
                    (z_t.size(0), z_v_patch.size(1)), 1.0 / z_v_patch.size(1), device=z_t.device
                )
                weights = torch.tensor([1.0, 0.0], device=z_t.device).expand(z_t.size(0), 2)
                logits = aux_lt
            elif ablate_modality == "keep_image":
                patch_attn = torch.full(
                    (z_v.size(0), z_v_patch.size(1)), 1.0 / z_v_patch.size(1), device=z_v.device
                )
                weights = torch.tensor([0.0, 1.0], device=z_v.device).expand(z_v.size(0), 2)
                logits = aux_lv
            else:
                grounded_ctx, patch_attn = self.cross_attn(z_t_seq, attention_mask, z_v_patch)
                attended_vis = torch.bmm(patch_attn.unsqueeze(1), z_v_patch).squeeze(1)
                vis_enriched = self.vis_fusion_proj(torch.cat([z_v, attended_vis], dim=-1))

                p_t = F.softmax(aux_lt.detach(), dim=-1)
                p_v = F.softmax(aux_lv.detach(), dim=-1)
                u_t = self._normalized_entropy(aux_lt.detach())
                u_v = self._normalized_entropy(aux_lv.detach())
                c_t = p_t.max(dim=-1, keepdim=True).values
                c_v = p_v.max(dim=-1, keepdim=True).values
                prob_agree = (p_t * p_v).sum(dim=-1, keepdim=True)
                p_att_c = patch_attn.detach().clamp(min=1e-8)
                attn_focus = 1.0 + (p_att_c * p_att_c.log()).sum(dim=-1, keepdim=True) / math.log(
                    max(2, patch_attn.size(-1))
                )

                zt_n = F.normalize(z_t.detach(), dim=-1)
                zv_n = F.normalize(vis_enriched.detach(), dim=-1)
                gate_in = torch.cat(
                    [zt_n, zv_n, u_t, u_v, c_t, c_v, prob_agree, attn_focus], dim=-1
                )
                gate_delta = 0.55 * torch.tanh(self.reliability_gate(gate_in))
                prior_logits = torch.cat(
                    [0.40 + 1.5 * (c_t - u_t), 1.5 * (c_v - u_v)], dim=-1
                )
                weights = F.softmax(prior_logits + gate_delta, dim=-1)
                w_t = weights[:, 0:1]
                w_v = weights[:, 1:2]

                cross_feat = torch.cat(
                    [grounded_ctx, attended_vis, z_t * attended_vis], dim=-1
                )
                delta_logits = self.cross_classifier(cross_feat)
                inter_gate = (0.5 + 0.5 * prob_agree) * (2.0 * w_t * w_v + 0.25)
                full_logits = (w_t * aux_lt + w_v * aux_lv) + (
                    self.res_scale.clamp(0.05, 0.80) * inter_gate * delta_logits
                )

                if self.training and self.modality_dropout > 0.0:
                    r = torch.rand(z_t.size(0), 1, device=z_t.device)
                    keep_t_mask = (r < 0.5 * self.modality_dropout).to(full_logits.dtype)
                    keep_v_mask = (
                        (r >= 0.5 * self.modality_dropout) & (r < self.modality_dropout)
                    ).to(full_logits.dtype)
                    full_mask = 1.0 - keep_t_mask - keep_v_mask
                    logits = full_mask * full_logits + keep_t_mask * aux_lt + keep_v_mask * aux_lv
                else:
                    logits = full_logits

            return {
                "logits": logits,
                "aux_text_logits": aux_lt,
                "aux_vis_logits": aux_lv,
                "modality_weights": weights,  # [B, 2] -> col 0: text trust, col 1: visual trust
                "patch_attn": patch_attn,     # [B, 49] -> 7x7 spatial attention map
            }

        # Determine active modality mask for baseline fusion mechanisms
        effective_mode = ablate_modality
        if effective_mode == "none" and self.training and self.modality_dropout > 0.0:
            r = random.random()
            if r < self.modality_dropout * 0.5:
                effective_mode = "keep_image"
            elif r < self.modality_dropout:
                effective_mode = "keep_text"

        if effective_mode == "keep_text":
            z_v = torch.zeros_like(z_v)
            z_v_patch = torch.zeros_like(z_v_patch)
        elif effective_mode == "keep_image":
            z_t = torch.zeros_like(z_t)
            z_t_seq = torch.zeros_like(z_t_seq)

        if self.fusion_type == "late_fusion":
            lt = self.text_head(z_t)
            lv = self.vis_head(z_v)
            if effective_mode == "keep_text":
                logits = lt
            elif effective_mode == "keep_image":
                logits = lv
            else:
                logits = self.late_alpha * lt + (1.0 - self.late_alpha) * lv
            return {"logits": logits, "aux_text_logits": lt, "aux_vis_logits": lv}

        if self.fusion_type == "early_concat":
            logits = self.classifier(torch.cat([z_t, z_v], dim=-1))
            return {"logits": logits}

        if self.fusion_type == "gmu":
            ht = torch.tanh(self.w_t(z_t))
            hv = torch.tanh(self.w_v(z_v))
            if effective_mode == "keep_text":
                gate = torch.ones_like(ht)
            elif effective_mode == "keep_image":
                gate = torch.zeros_like(hv)
            else:
                gate = torch.sigmoid(self.w_gate(torch.cat([z_t, z_v], dim=-1)))
            fused = gate * ht + (1.0 - gate) * hv
            return {"logits": self.classifier(fused), "gate_text_mean": gate.mean(dim=-1)}

        raise RuntimeError(f"Unhandled fusion_type: {self.fusion_type}")
