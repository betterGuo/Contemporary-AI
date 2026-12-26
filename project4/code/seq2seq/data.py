"""Data loading, strict train-only tokenization (BPE & Word-level), and batching for Multi30k.

Key guarantees:
1. Never alters the official bentrevett/multi30k train (29,000) / validation (1,014) / test (1,000) splits.
2. Fits tokenizers and vocabularies strictly on the `train` split to prevent any data leakage.
3. Supports both Joint Subword BPE (Metaspace, lossless detokenization) and Word-level tokenization
   for controlled representation ablation.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
from collections import Counter
from typing import Iterable, Iterator, Sequence

import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


@dataclass(frozen=True)
class TranslationPair:
    src: str
    trg: str


def normalize_text(text: str) -> str:
    """Clean redundant whitespace while preserving natural case and German diacritics."""
    text = text.replace("\u00a0", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def load_multi30k_splits(
    data_dir: Path,
    src_lang: str = "de",
    trg_lang: str = "en",
) -> dict[str, list[TranslationPair]]:
    """Load cached Multi30k JSONL splits without altering official split boundaries."""
    splits: dict[str, list[TranslationPair]] = {}
    expected = {"train": 29000, "validation": 1014, "test": 1000}
    for split_name, exp_len in expected.items():
        fpath = data_dir / f"{split_name}.jsonl"
        if not fpath.exists():
            raise FileNotFoundError(
                f"Missing {fpath}. Run `python code/download_assets.py` first."
            )
        pairs: list[TranslationPair] = []
        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                pairs.append(
                    TranslationPair(
                        src=normalize_text(obj[src_lang]),
                        trg=normalize_text(obj[trg_lang]),
                    )
                )
        if len(pairs) != exp_len:
            raise ValueError(f"Split {split_name} count {len(pairs)} != official {exp_len}")
        splits[split_name] = pairs
    return splits


class JointBPETokenizer:
    """SentencePiece-style Metaspace BPE tokenizer trained strictly on training pairs."""

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    @classmethod
    def train_from_pairs(
        cls,
        train_pairs: Sequence[TranslationPair],
        vocab_size: int = 4000,
        min_frequency: int = 2,
        save_path: Path | None = None,
    ) -> "JointBPETokenizer":
        tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
        tok.normalizer = normalizers.Sequence([normalizers.NFC()])
        tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁")
        tok.decoder = decoders.Metaspace(replacement="▁")

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
        )

        def _corpus_iter() -> Iterable[str]:
            for p in train_pairs:
                if p.src:
                    yield p.src
                if p.trg:
                    yield p.trg

        tok.train_from_iterator(_corpus_iter(), trainer=trainer)
        # Verify special token IDs match global constants
        for expected_id, sp_tok in enumerate(SPECIAL_TOKENS):
            actual_id = tok.token_to_id(sp_tok)
            assert actual_id == expected_id, f"Special token {sp_tok} got id {actual_id}"

        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            tok.save(str(save_path))
        return cls(tok)

    @classmethod
    def load(cls, path: Path) -> "JointBPETokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def encode_src(self, text: str, max_len: int = 80) -> list[int]:
        ids = self.tokenizer.encode(normalize_text(text)).ids[: max_len - 2]
        return [BOS_ID] + ids + [EOS_ID]

    def encode_trg(self, text: str, max_len: int = 80) -> list[int]:
        ids = self.tokenizer.encode(normalize_text(text)).ids[: max_len - 2]
        return [BOS_ID] + ids + [EOS_ID]

    def decode(self, ids: Sequence[int]) -> str:
        clean_ids: list[int] = []
        for idx in ids:
            i = int(idx)
            if i == EOS_ID:
                break
            if i in (PAD_ID, BOS_ID):
                continue
            clean_ids.append(i)
        return normalize_text(self.tokenizer.decode(clean_ids, skip_special_tokens=False).replace(UNK_TOKEN, ""))

    def id_to_piece(self, idx: int) -> str:
        piece = self.tokenizer.id_to_token(int(idx))
        return piece if piece is not None else UNK_TOKEN

    def pieces_from_ids(self, ids: Sequence[int]) -> list[str]:
        return [self.id_to_piece(int(i)) for i in ids]


_WORD_PUNCT_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def simple_word_tokenize(text: str) -> list[str]:
    return _WORD_PUNCT_RE.findall(normalize_text(text))


def simple_word_detokenize(tokens: Sequence[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"\s+'(s|m|re|ve|d|ll|t)\b", r"'\1", text, flags=re.IGNORECASE)
    return normalize_text(text)


class WordLevelTokenizer:
    """Joint word-level vocabulary trained strictly on training pairs for ablation against BPE."""

    def __init__(self, stoi: dict[str, int], itos: list[str], lowercase: bool = False):
        self.stoi = stoi
        self.itos = itos
        self.lowercase = lowercase

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def train_from_pairs(
        cls,
        train_pairs: Sequence[TranslationPair],
        max_vocab_size: int = 8000,
        min_frequency: int = 2,
        lowercase: bool = False,
        save_path: Path | None = None,
    ) -> "WordLevelTokenizer":
        counter: Counter[str] = Counter()
        for p in train_pairs:
            s_txt = p.src.lower() if lowercase else p.src
            t_txt = p.trg.lower() if lowercase else p.trg
            counter.update(simple_word_tokenize(s_txt))
            counter.update(simple_word_tokenize(t_txt))

        itos = list(SPECIAL_TOKENS)
        for tok, freq in counter.most_common():
            if freq < min_frequency:
                break
            if tok not in SPECIAL_TOKENS:
                itos.append(tok)
            if len(itos) >= max_vocab_size:
                break
        stoi = {w: i for i, w in enumerate(itos)}
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with save_path.open("w", encoding="utf-8") as f:
                json.dump({"itos": itos, "lowercase": lowercase}, f, ensure_ascii=False)
        return cls(stoi=stoi, itos=itos, lowercase=lowercase)

    @classmethod
    def load(cls, path: Path) -> "WordLevelTokenizer":
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        itos = obj["itos"]
        stoi = {w: i for i, w in enumerate(itos)}
        return cls(stoi=stoi, itos=itos, lowercase=obj.get("lowercase", False))

    def _encode(self, text: str, max_len: int = 80) -> list[int]:
        t = text.lower() if self.lowercase else text
        toks = simple_word_tokenize(t)[: max_len - 2]
        ids = [self.stoi.get(w, UNK_ID) for w in toks]
        return [BOS_ID] + ids + [EOS_ID]

    def encode_src(self, text: str, max_len: int = 80) -> list[int]:
        return self._encode(text, max_len=max_len)

    def encode_trg(self, text: str, max_len: int = 80) -> list[int]:
        return self._encode(text, max_len=max_len)

    def decode(self, ids: Sequence[int]) -> str:
        words: list[str] = []
        for idx in ids:
            i = int(idx)
            if i == EOS_ID:
                break
            if i in (PAD_ID, BOS_ID, UNK_ID):
                continue
            if 0 <= i < len(self.itos):
                words.append(self.itos[i])
        return simple_word_detokenize(words)

    def id_to_piece(self, idx: int) -> str:
        i = int(idx)
        return self.itos[i] if 0 <= i < len(self.itos) else UNK_TOKEN

    def pieces_from_ids(self, ids: Sequence[int]) -> list[str]:
        return [self.id_to_piece(int(i)) for i in ids]


class Seq2SeqDataset(Dataset):
    """Pre-encoded dataset returning token ID tensors and original strings."""

    def __init__(
        self,
        pairs: Sequence[TranslationPair],
        tokenizer: JointBPETokenizer | WordLevelTokenizer,
        max_len: int = 80,
    ):
        self.pairs = list(pairs)
        self.src_ids = [tokenizer.encode_src(p.src, max_len=max_len) for p in self.pairs]
        self.trg_ids = [tokenizer.encode_trg(p.trg, max_len=max_len) for p in self.pairs]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        return {
            "idx": idx,
            "src_ids": self.src_ids[idx],
            "trg_ids": self.trg_ids[idx],
            "src_text": self.pairs[idx].src,
            "trg_text": self.pairs[idx].trg,
        }


def collate_seq2seq(batch: list[dict]) -> dict:
    """Dynamic batch padding quantized to multiples of 8 to prevent Metal/MPS graph recompilation."""
    bsz = len(batch)
    raw_max_src = max(len(x["src_ids"]) for x in batch)
    raw_max_trg = max(len(x["trg_ids"]) for x in batch)
    max_src = ((raw_max_src + 7) // 8) * 8
    max_trg = ((raw_max_trg + 7) // 8) * 8

    src_tensor = torch.full((bsz, max_src), PAD_ID, dtype=torch.long)
    trg_tensor = torch.full((bsz, max_trg), PAD_ID, dtype=torch.long)
    src_lens = torch.empty(bsz, dtype=torch.long)
    trg_lens = torch.empty(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        s = item["src_ids"]
        t = item["trg_ids"]
        src_tensor[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        trg_tensor[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        src_lens[i] = len(s)
        trg_lens[i] = len(t)

    return {
        "indices": [x["idx"] for x in batch],
        "src_ids": src_tensor,
        "src_lens": src_lens,
        "trg_ids": trg_tensor,
        "trg_lens": trg_lens,
        "src_texts": [x["src_text"] for x in batch],
        "trg_texts": [x["trg_text"] for x in batch],
    }


class PoolBucketBatchSampler(Sampler[list[int]]):
    """Pooled length-bucketed batch sampler (standard NMT BucketIterator design).

    Minimizes <pad> waste by sorting local shuffled pools by total sequence length,
    then shuffling the resulting mini-batches so training remains unbiased across lengths.
    """

    def __init__(
        self,
        dataset: Seq2SeqDataset,
        batch_size: int,
        seed: int = 42,
        pool_factor: int = 16,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.pool_factor = pool_factor
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + 1009 * self.epoch)
        indices = list(range(len(self.dataset)))
        rng.shuffle(indices)

        pool_size = self.batch_size * self.pool_factor
        batches: list[list[int]] = []
        for start in range(0, len(indices), pool_size):
            pool = indices[start : start + pool_size]
            pool.sort(key=lambda idx: len(self.dataset.src_ids[idx]) + len(self.dataset.trg_ids[idx]))
            for b_start in range(0, len(pool), self.batch_size):
                batches.append(pool[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        self.epoch += 1
        yield from batches

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


def build_dataloaders(
    splits: dict[str, list[TranslationPair]],
    tokenizer: JointBPETokenizer | WordLevelTokenizer,
    batch_size: int = 128,
    eval_batch_size: int = 256,
    max_len: int = 80,
    seed: int = 42,
) -> dict[str, DataLoader]:
    train_ds = Seq2SeqDataset(splits["train"], tokenizer, max_len=max_len)
    val_ds = Seq2SeqDataset(splits["validation"], tokenizer, max_len=max_len)
    test_ds = Seq2SeqDataset(splits["test"], tokenizer, max_len=max_len)

    train_sampler = PoolBucketBatchSampler(train_ds, batch_size=batch_size, seed=seed)

    return {
        "train": DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            collate_fn=collate_seq2seq,
        ),
        "validation": DataLoader(
            val_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            collate_fn=collate_seq2seq,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            collate_fn=collate_seq2seq,
        ),
    }


def compute_corpus_stats(
    splits: dict[str, list[TranslationPair]],
    tokenizer: JointBPETokenizer | WordLevelTokenizer,
) -> dict:
    """Compute token count, length distribution, and OOV (<unk>) rates per split."""
    stats = {}
    for split_name, pairs in splits.items():
        src_word_lens = [len(simple_word_tokenize(p.src)) for p in pairs]
        trg_word_lens = [len(simple_word_tokenize(p.trg)) for p in pairs]
        src_toks = [tokenizer.encode_src(p.src)[1:-1] for p in pairs]
        trg_toks = [tokenizer.encode_trg(p.trg)[1:-1] for p in pairs]
        src_total = sum(len(x) for x in src_toks)
        trg_total = sum(len(x) for x in trg_toks)
        src_unks = sum(sum(1 for t in x if t == UNK_ID) for x in src_toks)
        trg_unks = sum(sum(1 for t in x if t == UNK_ID) for x in trg_toks)
        stats[split_name] = {
            "num_pairs": len(pairs),
            "src_word_len_mean": round(sum(src_word_lens) / len(pairs), 2),
            "trg_word_len_mean": round(sum(trg_word_lens) / len(pairs), 2),
            "src_tok_len_mean": round(src_total / len(pairs), 2),
            "trg_tok_len_mean": round(trg_total / len(pairs), 2),
            "src_tok_len_max": max(len(x) for x in src_toks),
            "trg_tok_len_max": max(len(x) for x in trg_toks),
            "src_unk_rate_pct": round(100.0 * src_unks / max(1, src_total), 3),
            "trg_unk_rate_pct": round(100.0 * trg_unks / max(1, trg_total), 3),
        }
    return stats
