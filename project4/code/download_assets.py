"""Download and cache Multi30k dataset and verify BERTScore backbone locally.

Strictly preserves the official bentrevett/multi30k train / validation / test splits
(29,000 / 1,014 / 1,000) and stores raw JSONL files in `.cache_local/multi30k/`
so that neither dataset files nor model checkpoints pollute the submission zip.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch


def _default_cache_dir() -> Path:
    here = Path(__file__).resolve()
    if len(here.parents) >= 3 and (here.parents[2] / ".cache_local").exists():
        return here.parents[2] / ".cache_local"
    return here.parents[1] / ".cache_local"


DEFAULT_CACHE_DIR = _default_cache_dir()


def download_multi30k(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, Path]:
    """Download bentrevett/multi30k via HuggingFace `datasets` and export JSONL splits."""
    from datasets import load_dataset

    out_dir = cache_dir / "multi30k"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_files = {
        "train": out_dir / "train.jsonl",
        "validation": out_dir / "validation.jsonl",
        "test": out_dir / "test.jsonl",
    }
    if all(p.exists() and p.stat().st_size > 0 for p in split_files.values()):
        print("[Multi30k] Found cached splits:", {k: str(v) for k, v in split_files.items()})
        return split_files

    print("[Multi30k] Downloading bentrevett/multi30k from HuggingFace...")
    ds = load_dataset("bentrevett/multi30k", cache_dir=str(cache_dir / "hf_datasets"))
    expected = {"train": 29000, "validation": 1014, "test": 1000}
    summary = {}
    for split, target_path in split_files.items():
        rows = ds[split]
        count = len(rows)
        assert count == expected[split], f"Unexpected {split} count: {count} != {expected[split]}"
        with target_path.open("w", encoding="utf-8") as f:
            for item in rows:
                record = {"de": item["de"].strip(), "en": item["en"].strip()}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        summary[split] = count
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "bentrevett/multi30k",
                "url": "https://huggingface.co/datasets/bentrevett/multi30k",
                "splits": summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print("[Multi30k] Saved official splits without modification:", summary)
    return split_files


def verify_bertscore_and_device() -> None:
    """Smoke-test microsoft/deberta-large-mnli BERTScore (matching Slide 6) and MPS."""
    from bert_score import BERTScorer

    mps_ok = torch.backends.mps.is_available()
    device = "mps" if mps_ok else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] PyTorch {torch.__version__}, MPS available={mps_ok}, selected={device}")

    cands = [
        "The cat sits on the mat.",
        "A man is playing guitar.",
    ]
    refs = [
        "A cat is sitting on the mat.",
        "Someone plays a guitar.",
    ]
    scorer = BERTScorer(
        model_type="microsoft/deberta-large-mnli",
        lang="en",
        device=device,
    )
    # Fix transformers>=5.x sentinel model_max_length (1e30) Rust uint64 overflow in bert_score 0.3.13
    if getattr(scorer._tokenizer, "model_max_length", 512) > 512:
        scorer._tokenizer.model_max_length = 512
    P, R, F1 = scorer.score(cands, refs, verbose=True)
    print("[BERTScore Smoke Test] P:", [round(x, 6) for x in P.tolist()])
    print("[BERTScore Smoke Test] R:", [round(x, 6) for x in R.tolist()])
    print("[BERTScore Smoke Test] F1:", [round(x, 6) for x in F1.tolist()])
    print("[BERTScore Smoke Test] Average F1:", round(F1.mean().item(), 6))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Multi30k and verify BERTScore backbone.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--skip-bertscore", action="store_true")
    args = parser.parse_args()

    download_multi30k(args.cache_dir)
    if not args.skip_bertscore:
        verify_bertscore_and_device()


if __name__ == "__main__":
    main()
