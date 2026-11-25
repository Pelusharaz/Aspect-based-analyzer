"""Phase 3: aspect-level sentiment classification (positive / negative / neutral).

* Baseline: VADER compound score on a window of words around the aspect
  span (the clause that mentions the aspect, not the whole review).
* Primary: a transformer already fine-tuned for aspect-based sentiment
  (``TRANSFORMER_MODEL``, a DeBERTa-v3 model trained on SemEval-style ABSA
  data), queried as the sentence pair (sentence, aspect span).
* A softmax confidence below ``threshold`` gives the label ``uncertain``.
  The threshold defaults to 0.6 and is tuned on the DEV half of the
  annotations by ``src.evaluation`` once annotations exist.

Transformer inference on a laptop CPU is slow, so it runs on at most
``ABSA_MAX_TRANSFORMER`` mentions (all annotated-pool reviews first, then a
seeded random sample). VADER labels every mention. The ``label`` column
holds the transformer label where available, else the VADER label, and
``label_source`` says which.

Usage::

    python -m src.sentiment_classifier
    python -m src.sentiment_classifier --max-transformer 0      # VADER only
"""
from __future__ import annotations

import argparse
import re
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

import config
from src.utils import get_logger, set_seed, torch_device

log = get_logger("sentiment", config.LOG_DIR / "sentiment.log")

LABELS = ("negative", "neutral", "positive")
TRANSFORMER_MODEL = "yangheng/deberta-v3-base-absa-v1.1"
DEFAULT_THRESHOLD = 0.6
VADER_POS, VADER_NEG = 0.05, -0.05
WINDOW = 6  # words either side of the aspect span
_CLAUSE_RE = re.compile(r"\b(?:but|however|although|though|yet|whereas|except)\b|[;:]", re.IGNORECASE)


# --------------------------------------------------------------------------
# VADER baseline
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _vader():
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        return SentimentIntensityAnalyzer()
    except ImportError:
        try:
            from nltk.sentiment import SentimentIntensityAnalyzer

            return SentimentIntensityAnalyzer()
        except Exception:
            return None


def aspect_window(sentence: str, span: str, window: int = WINDOW) -> str:
    """The clause containing *span*, trimmed to +-window words around it."""
    low = sentence.lower()
    pos = low.find(span.lower()) if span else -1
    if pos < 0:
        return sentence
    # restrict to the clause: cut at contrast markers before/after the span
    start = 0
    for m in _CLAUSE_RE.finditer(sentence):
        if m.end() <= pos:
            start = m.end()
        elif m.start() >= pos + len(span):
            sentence = sentence[:m.start()]
            break
    clause = sentence[start:]
    words = clause.split()
    rel = clause.lower().find(span.lower())
    idx = len(clause[:max(rel, 0)].split())
    n_span = max(1, len(span.split()))
    return " ".join(words[max(0, idx - window): idx + n_span + window])


def vader_scores(windows: list[str]) -> np.ndarray:
    sia = _vader()
    if sia is None:
        raise ImportError("Install vaderSentiment (pip install vaderSentiment).")
    return np.array([sia.polarity_scores(w)["compound"] for w in windows])


def vader_label(score: float) -> str:
    return "positive" if score >= VADER_POS else "negative" if score <= VADER_NEG else "neutral"


# --------------------------------------------------------------------------
# Transformer
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _transformer():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_MODEL).eval().to(torch_device())
        torch.set_num_threads(max(1, torch.get_num_threads()))
        id2label = {i: l.lower() for i, l in model.config.id2label.items()}
        log.info("Loaded %s (labels %s)", TRANSFORMER_MODEL, id2label)
        return tok, model, id2label
    except Exception as exc:
        log.warning("Transformer unavailable (%s); using VADER only", exc)
        return None


def transformer_available() -> bool:
    return _transformer() is not None


def transformer_predict(sentences: list[str], spans: list[str], batch_size: int = 32
                        ) -> tuple[list[str], np.ndarray]:
    """Labels and confidences for (sentence, aspect) pairs."""
    loaded = _transformer()
    if loaded is None:
        raise RuntimeError("transformer not available")
    import torch

    tok, model, id2label = loaded
    n = len(sentences)
    # Batch similar lengths together: far less padding, same predictions.
    order = sorted(range(n), key=lambda j: len(sentences[j]))
    sentences = [sentences[j] for j in order]
    spans = [spans[j] for j in order]
    labels, confs = [], []
    for i in range(0, n, batch_size):
        enc = tok(sentences[i:i + batch_size], spans[i:i + batch_size], truncation=True,
                  max_length=128, padding=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            probs = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
        best = probs.argmax(axis=1)
        labels += [id2label[int(b)] for b in best]
        confs += probs.max(axis=1).tolist()
        if (i // batch_size) % 50 == 0:
            log.info("  transformer: %d / %d", min(i + batch_size, n), n)
    out_labels, out_confs = [None] * n, np.empty(n)
    for pos, j in enumerate(order):  # restore the caller's order
        out_labels[j], out_confs[j] = labels[pos], confs[pos]
    return out_labels, out_confs


def load_threshold() -> float:
    try:
        return float(config.THRESHOLD_FILE.read_text().strip())
    except (OSError, ValueError):
        return DEFAULT_THRESHOLD


def apply_threshold(labels, confs, threshold: float) -> list[str]:
    return [l if c >= threshold else "uncertain" for l, c in zip(labels, confs)]


# --------------------------------------------------------------------------
# Whole-table classification
# --------------------------------------------------------------------------
def classify(mentions: pd.DataFrame, max_transformer: int, seed: int,
             priority_ids: set[str] | None = None) -> pd.DataFrame:
    out = mentions.copy()
    windows = [aspect_window(s, a) for s, a in zip(out["sentence"], out["aspect_span"])]
    out["vader_score"] = vader_scores(windows)
    out["vader_label"] = out["vader_score"].map(vader_label)
    out["tf_label"] = pd.Series([None] * len(out), dtype=object)
    out["tf_conf"] = np.nan

    if max_transformer > 0 and len(out) and transformer_available():
        prio = out["review_id"].isin(priority_ids or set())
        chosen = out.index[prio].tolist()
        rest = out.index[~prio]
        room = max(0, max_transformer - len(chosen))
        if room:
            rng = np.random.default_rng(seed)
            chosen += rng.choice(rest, size=min(room, len(rest)), replace=False).tolist()
        chosen = sorted(chosen)
        log.info("Transformer on %d of %d mentions (%d from the annotation pool)",
                 len(chosen), len(out), int(prio.sum()))
        labels, confs = transformer_predict(out.loc[chosen, "sentence"].tolist(),
                                            out.loc[chosen, "aspect_span"].tolist())
        out.loc[chosen, "tf_label"] = labels
        out.loc[chosen, "tf_conf"] = confs

    threshold = load_threshold()
    has_tf = out["tf_label"].notna()
    out["label"] = out["vader_label"]
    out.loc[has_tf, "label"] = apply_threshold(out.loc[has_tf, "tf_label"],
                                               out.loc[has_tf, "tf_conf"], threshold)
    out["label_source"] = np.where(has_tf, "transformer", "vader")
    out.attrs["threshold"] = threshold
    return out


def analyse_text(text: str, use_transformer: bool = True) -> pd.DataFrame:
    """Aspects and their sentiment for one review (dashboard Review Analyzer)."""
    from src.aspect_extractor import extract_from_text

    mentions = extract_from_text(text)
    if mentions.empty:
        return mentions
    return classify(mentions, max_transformer=len(mentions) if use_transformer else 0,
                    seed=config.RANDOM_SEED)


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--max-transformer", type=int, default=config.MAX_TRANSFORMER,
                    help="cap on mentions sent to the transformer (0 = VADER only)")
    args = ap.parse_args(argv)
    config.ensure_dirs()
    set_seed(config.RANDOM_SEED)
    if not config.ASPECTS_FILE.exists():
        log.error("%s not found. Run `python -m src.aspect_extractor` first.", config.ASPECTS_FILE)
        return 1
    mentions = pd.read_parquet(config.ASPECTS_FILE)
    prio = set()
    if config.EXCLUDED_IDS_FILE.exists():
        prio = set(config.EXCLUDED_IDS_FILE.read_text(encoding="utf-8").split())
    result = classify(mentions, args.max_transformer, config.RANDOM_SEED, prio)
    result.to_parquet(config.SENTIMENT_FILE, index=False)
    summary = result.groupby(["aspect_category", "label"]).size().unstack(fill_value=0)
    summary.to_csv(config.OUTPUTS_DIR / "aspect_sentiment_counts.csv")
    log.info("Wrote %s (threshold %.2f)\n%s", config.SENTIMENT_FILE, result.attrs["threshold"],
             summary.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(run())
