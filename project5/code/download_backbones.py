"""Download and smoke-verify pretrained vision and language backbones for Lab 5.

Backbones verified:
1. cardiffnlp/twitter-roberta-base-sentiment-latest (domain-specialized tweet language encoder)
2. roberta-base (general English language encoder for backbone alignment ablation)
3. openai/clip-vit-base-patch32 (contrastively aligned vision-language dual encoder)
4. torchvision ResNet-50 IMAGENET1K_V2 (classical ImageNet object-recognition visual baseline)
"""

from __future__ import annotations

import torch
from torchvision.models import resnet50, ResNet50_Weights
from transformers import (
    AutoModel,
    AutoTokenizer,
    CLIPModel,
    CLIPProcessor,
)


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Backbones] PyTorch {torch.__version__} | device={device}")

    for text_id in ("cardiffnlp/twitter-roberta-base-sentiment-latest", "roberta-base"):
        print(f"[Backbones] Loading {text_id} ...")
        tok = AutoTokenizer.from_pretrained(text_id)
        mdl = AutoModel.from_pretrained(text_id)
        inp = tok(["Energetic training today! #happy"], return_tensors="pt")
        with torch.no_grad():
            out = mdl(**inp)
        print(f"  -> OK: hidden shape = {tuple(out.last_hidden_state.shape)}")

    clip_id = "openai/clip-vit-base-patch32"
    print(f"[Backbones] Loading {clip_id} ...")
    proc = CLIPProcessor.from_pretrained(clip_id)
    clip_mdl = CLIPModel.from_pretrained(clip_id)
    from PIL import Image

    dummy_img = Image.new("RGB", (224, 224), color=(128, 160, 200))
    c_inp = proc(text=["a sunny happy photo"], images=dummy_img, return_tensors="pt", padding=True)
    with torch.no_grad():
        v_out = clip_mdl.vision_model(pixel_values=c_inp["pixel_values"])
        t_out = clip_mdl.text_model(input_ids=c_inp["input_ids"], attention_mask=c_inp["attention_mask"])
    print(
        f"  -> OK: CLIP vision tokens = {tuple(v_out.last_hidden_state.shape)}, "
        f"CLIP text tokens = {tuple(t_out.last_hidden_state.shape)}"
    )

    print("[Backbones] Loading torchvision ResNet-50 IMAGENET1K_V2 ...")
    rn = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    rn.eval()
    with torch.no_grad():
        feat = rn(torch.randn(1, 3, 224, 224))
    print(f"  -> OK: ResNet-50 output = {tuple(feat.shape)}")
    print("[Backbones] All 4 pretrained backbones verified and cached!")


if __name__ == "__main__":
    main()
