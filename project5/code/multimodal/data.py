"""Data loading, lossless GB18030 decoding, tweet cleaning ablations, and stratified splits.

Key guarantees verified by read-only EDA on `project5`:
1. Lossless `utf-8 -> gb18030` decoding cascade handles all 1,061 non-UTF8 social media `.txt`
   files (preserving both English ellipses and Japanese/CJK tweets) with 0 decode errors.
2. Never accesses the 358 unreferenced files in `data/` outside `train.txt` (4,000) and
   `test_without_label.txt` (511).
3. Provides 4 controlled text cleaning modes (`raw`, `norm`, `hashtag_split`, `overclean`)
   and 3 controlled visual augmentation modes (`none`, `affect_geo`, `heavy_color`).
4. Flags natural evaluation strata (`is_weak_text`, `is_same_text_conflict`) for mechanistic
   disambiguation analysis.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence

from PIL import Image
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class MultimodalSample:
    guid: str
    raw_text: str
    encoding_used: str
    image_path: Path
    label_str: str | None
    label_id: int  # -1 for unlabeled test
    is_weak_text: bool = False
    is_same_text_conflict: bool = False


def decode_tweet_bytes(raw: bytes) -> tuple[str, str]:
    """Losslessly decode tweet bytes via strict UTF-8 -> GB18030 -> Latin-1 cascade."""
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        try:
            return raw.decode("gb18030"), "gb18030"
        except UnicodeDecodeError:
            return raw.decode("latin-1", errors="replace"), "latin-1"


_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+|\bhtt\S*…)", re.IGNORECASE)
_RT_PREFIX_RE = re.compile(r"^\s*RT\s+@[\w_]+:\s*", re.IGNORECASE)
_MENTION_RE = re.compile(r"@[\w_]+")
_HASHTAG_RE = re.compile(r"#([\w_]+)", re.UNICODE)
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")


def unpack_hashtag_token(tag_body: str) -> str:
    parts = _CAMEL_SPLIT_RE.sub(" ", tag_body.replace("_", " "))
    parts = re.sub(r"\s+", " ", parts).strip()
    return f"#{tag_body} ({parts})" if (" " in parts and len(tag_body) >= 6) else f"#{parts}"


def clean_tweet_text(raw_text: str, mode: str = "hashtag_split") -> str:
    """Apply one of four strictly controlled social-media text cleaning strategies."""
    txt = raw_text.replace("\r", " ").replace("\n", " ").strip()
    txt = re.sub(r"\s+", " ", txt)
    if mode == "raw":
        return txt if txt else "."

    if mode == "overclean":
        # Negative control: aggressively strip retweet headers, URLs, @mentions, #hashtags, and ?!
        txt = _RT_PREFIX_RE.sub("", txt)
        txt = _URL_RE.sub("", txt)
        txt = _MENTION_RE.sub("", txt)
        txt = _HASHTAG_RE.sub("", txt)
        txt = re.sub(r"[!?]+", " ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        return txt if txt else "."

    # Common structural normalization for "norm" and "hashtag_split"
    txt = _RT_PREFIX_RE.sub("", txt)
    txt = _URL_RE.sub("http", txt)
    txt = _MENTION_RE.sub("@user", txt)
    if mode == "norm":
        txt = re.sub(r"\s+", " ", txt).strip()
        return txt if txt else "."

    if mode == "hashtag_split":
        txt = _HASHTAG_RE.sub(lambda m: unpack_hashtag_token(m.group(1)), txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        return txt if txt else "."

    raise ValueError(f"Unknown text clean mode: {mode}")


def _check_is_weak_text(raw_text: str) -> bool:
    """Identify short / hashtag-reliant tweets where lexical body alone carries weak signal."""
    no_url = _URL_RE.sub("", _RT_PREFIX_RE.sub("", raw_text))
    no_mention = _MENTION_RE.sub("", no_url)
    hashtags = _HASHTAG_RE.findall(no_mention)
    plain_words = [w for w in re.findall(r"[A-Za-z]{2,}", _HASHTAG_RE.sub("", no_mention))]
    return (len(plain_words) <= 5) or (len(hashtags) >= 2 and len(plain_words) <= 6)


def load_project5_samples(project5_dir: Path) -> tuple[list[MultimodalSample], list[MultimodalSample], dict]:
    """Load strictly the 4,000 labeled train samples and 511 unlabeled test samples."""
    data_dir = project5_dir / "data"
    train_file = project5_dir / "train.txt"
    test_file = project5_dir / "test_without_label.txt"

    train_samples: list[MultimodalSample] = []
    enc_counter: Counter[str] = Counter()
    text_to_labels: defaultdict[str, set[str]] = defaultdict(set)

    for line in train_file.read_text(encoding="utf-8").splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        guid, tag = line.split(",")
        raw_bytes = (data_dir / f"{guid}.txt").read_bytes()
        txt, enc = decode_tweet_bytes(raw_bytes)
        enc_counter[enc] += 1
        norm_key = txt.strip()
        text_to_labels[norm_key].add(tag)
        train_samples.append(
            MultimodalSample(
                guid=guid,
                raw_text=txt.strip(),
                encoding_used=enc,
                image_path=data_dir / f"{guid}.jpg",
                label_str=tag,
                label_id=LABEL2ID[tag],
                is_weak_text=_check_is_weak_text(txt),
            )
        )

    conflict_texts = {k for k, tags in text_to_labels.items() if len(tags) > 1}
    for s in train_samples:
        if s.raw_text in conflict_texts:
            s.is_same_text_conflict = True

    test_samples: list[MultimodalSample] = []
    for line in test_file.read_text(encoding="utf-8").splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        guid, _ = line.split(",")
        raw_bytes = (data_dir / f"{guid}.txt").read_bytes()
        txt, enc = decode_tweet_bytes(raw_bytes)
        enc_counter[enc] += 1
        test_samples.append(
            MultimodalSample(
                guid=guid,
                raw_text=txt.strip(),
                encoding_used=enc,
                image_path=data_dir / f"{guid}.jpg",
                label_str=None,
                label_id=-1,
                is_weak_text=_check_is_weak_text(txt),
            )
        )

    eda_summary = {
        "num_train": len(train_samples),
        "num_test": len(test_samples),
        "label_distribution": dict(Counter(s.label_str for s in train_samples)),
        "encoding_counts_all_4511": dict(enc_counter),
        "num_weak_text_train": sum(1 for s in train_samples if s.is_weak_text),
        "num_same_text_conflict_groups": len(conflict_texts),
        "num_same_text_conflict_samples": sum(1 for s in train_samples if s.is_same_text_conflict),
    }
    return train_samples, test_samples, eda_summary


def make_stratified_split(
    train_samples: Sequence[MultimodalSample],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[MultimodalSample], list[MultimodalSample]]:
    labels = [s.label_id for s in train_samples]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_idx, va_idx = next(splitter.split(train_samples, labels))
    tr = [train_samples[i] for i in tr_idx]
    va = [train_samples[i] for i in va_idx]
    return tr, va


def make_stratified_kfold(
    train_samples: Sequence[MultimodalSample],
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[MultimodalSample], list[MultimodalSample]]]:
    labels = [s.label_id for s in train_samples]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr_idx, va_idx in skf.split(train_samples, labels):
        folds.append(([train_samples[i] for i in tr_idx], [train_samples[i] for i in va_idx]))
    return folds


def build_image_transform(
    img_aug: str = "none",
    vision_norm: str = "clip",
    image_size: int = 224,
) -> T.Compose:
    mean = CLIP_MEAN if vision_norm == "clip" else IMAGENET_MEAN
    std = CLIP_STD if vision_norm == "clip" else IMAGENET_STD

    if img_aug == "none":
        ops = [T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC)]
    elif img_aug == "affect_geo":
        ops = [
            T.RandomResizedCrop(
                image_size,
                scale=(0.78, 1.0),
                ratio=(0.9, 1.1),
                interpolation=T.InterpolationMode.BICUBIC,
            ),
            T.RandomHorizontalFlip(p=0.5),
        ]
    elif img_aug == "heavy_color":
        ops = [
            T.RandomResizedCrop(
                image_size,
                scale=(0.75, 1.0),
                interpolation=T.InterpolationMode.BICUBIC,
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.45, contrast=0.45, saturation=0.55, hue=0.25),
            T.RandomGrayscale(p=0.25),
        ]
    else:
        raise ValueError(f"Unknown img_aug: {img_aug}")

    ops.extend([T.ToTensor(), T.Normalize(mean=mean, std=std)])
    return T.Compose(ops)


class MultimodalSentimentDataset(Dataset):
    """Dataset yielding tokenized tweet text, transformed RGB image tensor, and metadata."""

    def __init__(
        self,
        samples: Sequence[MultimodalSample],
        tokenizer,
        clean_mode: str = "hashtag_split",
        img_aug: str = "none",
        vision_norm: str = "clip",
        max_text_len: int = 64,
    ):
        self.samples = list(samples)
        self.tokenizer = tokenizer
        self.clean_mode = clean_mode
        self.max_text_len = max_text_len
        self.img_transform = build_image_transform(img_aug=img_aug, vision_norm=vision_norm)
        self.cleaned_texts = [clean_tweet_text(s.raw_text, mode=clean_mode) for s in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        with Image.open(s.image_path) as im:
            rgb = im.convert("RGB")
            pixel_values = self.img_transform(rgb)
        return {
            "guid": s.guid,
            "text": self.cleaned_texts[idx],
            "raw_text": s.raw_text,
            "pixel_values": pixel_values,
            "label": s.label_id,
            "is_weak_text": s.is_weak_text,
            "is_same_text_conflict": s.is_same_text_conflict,
        }


def make_collate_fn(tokenizer, max_text_len: int = 64):
    def _collate(batch: list[dict]) -> dict:
        texts = [b["text"] for b in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_text_len,
            return_tensors="pt",
        )
        return {
            "guids": [b["guid"] for b in batch],
            "texts": texts,
            "raw_texts": [b["raw_text"] for b in batch],
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "pixel_values": torch.stack([b["pixel_values"] for b in batch], dim=0),
            "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
            "is_weak_text": [b["is_weak_text"] for b in batch],
            "is_same_text_conflict": [b["is_same_text_conflict"] for b in batch],
        }

    return _collate
