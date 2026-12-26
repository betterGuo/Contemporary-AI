"""Unified Vision and Text backbone wrappers for controlled multimodal fusion experiments.

Supported backbone pairs (`backbone_combo`):
  - `b3_twitter_clip` (Default / Proposed):
      Text   = `cardiffnlp/twitter-roberta-base-sentiment-latest`
      Vision = `openai/clip-vit-base-patch32` (vision tower, 7x7 = 49 spatial patches)
  - `b2_clip_native`:
      Text   = `openai/clip-vit-base-patch32` (text tower)
      Vision = `openai/clip-vit-base-patch32` (vision tower)
  - `b1_roberta_resnet50`:
      Text   = `roberta-base`
      Vision = `torchvision.models.resnet50(IMAGENET1K_V2)` (`layer4` 7x7 = 49 spatial cells)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from transformers import AutoModel, AutoTokenizer, CLIPModel


BACKBONE_COMBOS = {
    "b3_twitter_clip": {
        "label": "B3: Twitter-RoBERTa + CLIP ViT-B/32",
        "text_type": "hf_auto",
        "text_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "vision_type": "clip_vit",
        "vision_id": "openai/clip-vit-base-patch32",
        "vision_norm": "clip",
    },
    "b2_clip_native": {
        "label": "B2: CLIP ViT-B/32 (Native Dual-Tower)",
        "text_type": "clip_text",
        "text_id": "openai/clip-vit-base-patch32",
        "vision_type": "clip_vit",
        "vision_id": "openai/clip-vit-base-patch32",
        "vision_norm": "clip",
    },
    "b1_roberta_resnet50": {
        "label": "B1: RoBERTa-base + ResNet-50 (ImageNet)",
        "text_type": "hf_auto",
        "text_id": "roberta-base",
        "vision_type": "resnet50",
        "vision_id": "IMAGENET1K_V2",
        "vision_norm": "imagenet",
    },
}


def load_text_tokenizer(backbone_combo: str):
    cfg = BACKBONE_COMBOS[backbone_combo]
    tok = AutoTokenizer.from_pretrained(cfg["text_id"])
    if getattr(tok, "model_max_length", 512) > 512:
        tok.model_max_length = 512
    return tok


class TextBackboneWrapper(nn.Module):
    """Extracts token sequence [B, L, D_t] and masked mean-pooled global vector [B, D_t]."""

    def __init__(self, text_type: str, text_id: str, unfreeze_layers: int = 3):
        super().__init__()
        self.text_type = text_type
        if text_type == "hf_auto":
            self.encoder = AutoModel.from_pretrained(text_id)
            self.out_dim = int(self.encoder.config.hidden_size)
            self._configure_freezing_roberta(unfreeze_layers)
        elif text_type == "clip_text":
            clip_full = CLIPModel.from_pretrained(text_id)
            self.encoder = clip_full.text_model
            self.proj = clip_full.text_projection
            self.out_dim = int(clip_full.config.projection_dim)
            self._configure_freezing_clip_text(unfreeze_layers)
        else:
            raise ValueError(f"Unsupported text_type: {text_type}")

    def _configure_freezing_roberta(self, unfreeze_layers: int) -> None:
        if unfreeze_layers < 0:
            return  # Full unfreeze
        for p in self.encoder.parameters():
            p.requires_grad = False
        if unfreeze_layers > 0:
            layers = self.encoder.encoder.layer
            for block in layers[-unfreeze_layers:]:
                for p in block.parameters():
                    p.requires_grad = True
            if getattr(self.encoder, "pooler", None) is not None:
                for p in self.encoder.pooler.parameters():
                    p.requires_grad = True

    def _configure_freezing_clip_text(self, unfreeze_layers: int) -> None:
        if unfreeze_layers < 0:
            return
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.proj.parameters():
            p.requires_grad = True
        if unfreeze_layers > 0:
            for block in self.encoder.encoder.layers[-unfreeze_layers:]:
                for p in block.parameters():
                    p.requires_grad = True
            for p in self.encoder.final_layer_norm.parameters():
                p.requires_grad = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state.contiguous()  # [B, L, D]
        if self.text_type == "clip_text":
            seq = self.proj(seq)
            pooled = self.proj(out.pooler_output)
            return seq, pooled
        mask_f = attention_mask.unsqueeze(-1).to(seq.dtype)
        # Blend CLS/BOS anchor (0.5) + masked mean pooling (0.5) for robust tweet summary
        mean_pool = (seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        pooled = 0.5 * seq[:, 0, :] + 0.5 * mean_pool
        return seq, pooled


class VisionBackboneWrapper(nn.Module):
    """Extracts 49 spatial patch tokens [B, 49, D_v] (7x7 grid) and global vector [B, D_v]."""

    def __init__(self, vision_type: str, vision_id: str, unfreeze_layers: int = 2):
        super().__init__()
        self.vision_type = vision_type
        if vision_type == "clip_vit":
            clip_full = CLIPModel.from_pretrained(vision_id)
            self.encoder = clip_full.vision_model
            self.out_dim = int(self.encoder.config.hidden_size)  # 768
            self._configure_freezing_clip_vit(unfreeze_layers)
        elif vision_type == "resnet50":
            rn = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            self.stem_and_layers = nn.Sequential(
                rn.conv1,
                rn.bn1,
                rn.relu,
                rn.maxpool,
                rn.layer1,
                rn.layer2,
                rn.layer3,
                rn.layer4,
            )
            self.out_dim = 2048
            self._configure_freezing_resnet(unfreeze_layers)
        else:
            raise ValueError(f"Unsupported vision_type: {vision_type}")

    def _configure_freezing_clip_vit(self, unfreeze_layers: int) -> None:
        if unfreeze_layers < 0:
            return
        for p in self.encoder.parameters():
            p.requires_grad = False
        if unfreeze_layers > 0:
            for block in self.encoder.encoder.layers[-unfreeze_layers:]:
                for p in block.parameters():
                    p.requires_grad = True
            for p in self.encoder.post_layernorm.parameters():
                p.requires_grad = True

    def _configure_freezing_resnet(self, unfreeze_layers: int) -> None:
        if unfreeze_layers < 0:
            return
        for p in self.stem_and_layers.parameters():
            p.requires_grad = False
        if unfreeze_layers > 0:
            # Unfreeze layer4 (index -1)
            for p in self.stem_and_layers[-1].parameters():
                p.requires_grad = True

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.vision_type == "clip_vit":
            out = self.encoder(pixel_values=pixel_values)
            tokens = out.last_hidden_state.contiguous()  # [B, 50, 768]
            cls_vec = out.pooler_output.contiguous()  # [B, 768]
            patches = tokens[:, 1:, :].contiguous()  # [B, 49, 768] (7x7 grid)
            return patches, cls_vec

        feat_map = self.stem_and_layers(pixel_values)  # [B, 2048, 7, 7]
        bsz, c_dim, h, w = feat_map.shape
        patches = feat_map.permute(0, 2, 3, 1).contiguous().reshape(bsz, h * w, c_dim)  # [B, 49, 2048]
        pooled = patches.mean(dim=1)
        return patches, pooled
