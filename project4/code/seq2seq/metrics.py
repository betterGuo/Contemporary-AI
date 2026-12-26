"""Unified evaluation metrics required by Lab 4 specification (Slides 5 & 6):

1. BLEU-1, BLEU-2, BLEU-4 (corpus-level BLEU on detokenized natural English sentences,
   plus SacreBLEU cross-check)
2. ROUGE-L (corpus mean F1)
3. BERTScore Average F1 using `microsoft/deberta-large-mnli` (`lang="en"`, default settings)
"""

from __future__ import annotations

import re
from typing import Sequence

from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import sacrebleu


_EVAL_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_CACHED_BERTSCORER = {}


def tokenize_for_bleu(text: str) -> list[str]:
    """Standard punctuation-aware English tokenization for corpus BLEU-1/2/4."""
    return _EVAL_TOKEN_RE.findall(text.strip().lower())


def compute_lexical_metrics(
    hypotheses: Sequence[str],
    references: Sequence[str],
) -> dict[str, float]:
    """Compute BLEU-1, BLEU-2, BLEU-4 (in %), SacreBLEU, and ROUGE-L F1 (in %)."""
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have identical length")

    tok_hyps = [tokenize_for_bleu(h) for h in hypotheses]
    tok_refs = [[tokenize_for_bleu(r)] for r in references]
    smooth = SmoothingFunction().method1

    bleu1 = 100.0 * corpus_bleu(tok_refs, tok_hyps, weights=(1.0, 0.0, 0.0, 0.0), smoothing_function=smooth)
    bleu2 = 100.0 * corpus_bleu(tok_refs, tok_hyps, weights=(0.5, 0.5, 0.0, 0.0), smoothing_function=smooth)
    bleu4 = 100.0 * corpus_bleu(
        tok_refs, tok_hyps, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth
    )
    sacre_bleu4 = sacrebleu.corpus_bleu(list(hypotheses), [list(references)], lowercase=True).score

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l_f1 = (
        100.0
        * sum(scorer.score(ref, hyp)["rougeL"].fmeasure for hyp, ref in zip(hypotheses, references))
        / max(1, len(hypotheses))
    )

    return {
        "bleu1": round(float(bleu1), 2),
        "bleu2": round(float(bleu2), 2),
        "bleu4": round(float(bleu4), 2),
        "sacrebleu": round(float(sacre_bleu4), 2),
        "rouge_l": round(float(rouge_l_f1), 2),
    }


def compute_bertscore(
    hypotheses: Sequence[str],
    references: Sequence[str],
    device: str | None = None,
    batch_size: int = 64,
) -> dict[str, float]:
    """Compute BERTScore Precision, Recall, and Average F1 using microsoft/deberta-large-mnli."""
    import torch
    from bert_score import BERTScorer

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    cache_key = ("microsoft/deberta-large-mnli", device)
    if cache_key not in _CACHED_BERTSCORER:
        sc = BERTScorer(
            model_type="microsoft/deberta-large-mnli",
            lang="en",
            device=device,
            batch_size=batch_size,
        )
        if getattr(sc._tokenizer, "model_max_length", 512) > 512:
            sc._tokenizer.model_max_length = 512
        _CACHED_BERTSCORER[cache_key] = sc
    scorer = _CACHED_BERTSCORER[cache_key]
    # Guard against empty string edge cases in bert_score
    safe_hyps = [h if h.strip() else "." for h in hypotheses]
    safe_refs = [r if r.strip() else "." for r in references]
    P, R, F1 = scorer.score(safe_hyps, safe_refs, batch_size=batch_size, verbose=False)
    return {
        "bertscore_p": round(100.0 * float(P.mean().item()), 2),
        "bertscore_r": round(100.0 * float(R.mean().item()), 2),
        "bertscore_f1": round(100.0 * float(F1.mean().item()), 2),
        "bertscore_f1_raw": round(float(F1.mean().item()), 6),
    }


def evaluate_all_metrics(
    hypotheses: Sequence[str],
    references: Sequence[str],
    include_bertscore: bool = True,
    device: str | None = None,
) -> dict[str, float]:
    res = compute_lexical_metrics(hypotheses, references)
    if include_bertscore:
        res.update(compute_bertscore(hypotheses, references, device=device))
    return res
