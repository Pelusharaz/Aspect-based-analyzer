"""Phase 4: evaluation.

Three kinds of evaluation, kept strictly apart in the outputs:

1. **Gold evaluation** (the only numbers that may be reported as model
   quality) against your manual annotations in ``config.ANNOTATIONS_FILE``
   (columns: review_id, aspect_category, aspect_span, polarity, notes;
   one row per review x aspect; polarity in positive/negative/neutral):

   * aspect detection: precision / recall / F1 of (review, aspect_category)
     pairs, micro-averaged and per category;
   * sentiment: accuracy, per-class precision/recall/F1, macro and weighted
     F1, confusion matrix, on pairs where both gold and prediction exist;
     reported for the DEV and TEST halves separately;
   * the "uncertain" threshold is tuned on DEV only (maximising macro F1 of
     the confident predictions times coverage) and written to
     ``config.THRESHOLD_FILE``; TEST is never used for tuning;
   * inter-annotator agreement: Cohen's kappa on the overlap items if
     ``config.ANNOTATIONS_SECOND_FILE`` exists.

2. **Silver evaluation** against ``config.ANNOTATIONS_LLM_FILE``, labels
   drafted by an LLM. This measures agreement with another model, NOT
   accuracy. It never writes the uncertainty threshold and is stored under
   ``metrics["silver"]``, never under ``metrics["gold"]``.

3. **Proxy checks** (sanity checks, NOT accuracy): agreement between VADER
   and the transformer, and agreement of review-level predicted sentiment
   with the star rating (1-2 negative, 4-5 positive). Star ratings are not
   aspect labels, so these numbers only show whether the pipeline behaves
   plausibly.

Outputs: ``outputs/evaluation/evaluation_report.md`` and ``metrics.json``.

Usage::

    python -m src.evaluation
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import config
from src.utils import get_logger

log = get_logger("evaluation", config.LOG_DIR / "evaluation.log")
POLARITIES = ["negative", "neutral", "positive"]


# --------------------------------------------------------------------------
# Metric helpers
# --------------------------------------------------------------------------
def aspect_detection_scores(gold: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """P/R/F1 over (review_id, aspect_category) pairs, restricted to gold reviews."""
    reviews = set(gold["review_id"])  # includes reviews annotated as NONE (no aspect)
    real = gold[~gold["aspect_category"].str.lower().isin(["none", ""])]
    g = set(map(tuple, real[["review_id", "aspect_category"]].drop_duplicates().to_numpy()))
    p_df = pred[pred["review_id"].isin(reviews)]
    p = set(map(tuple, p_df[["review_id", "aspect_category"]].drop_duplicates().to_numpy()))

    def prf(gs, ps):
        tp = len(gs & ps)
        prec = tp / len(ps) if ps else 0.0
        rec = tp / len(gs) if gs else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                "tp": tp, "n_gold": len(gs), "n_pred": len(ps)}

    per_cat = {}
    for cat in sorted({c for _, c in g | p}):
        per_cat[cat] = prf({x for x in g if x[1] == cat}, {x for x in p if x[1] == cat})
    return {"micro": prf(g, p), "per_category": per_cat}


def sentiment_scores(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    if len(y_true) == 0:
        return {"n": 0}
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=POLARITIES, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=POLARITIES, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=POLARITIES, average="weighted",
                                            zero_division=0)), 4),
        "per_class": {c: {"precision": round(float(p), 4), "recall": round(float(r), 4),
                          "f1": round(float(f), 4), "support": int(s)}
                      for c, p, r, f, s in zip(POLARITIES, prec, rec, f1, sup)},
        "confusion_matrix": {"labels": POLARITIES,
                             "matrix": confusion_matrix(y_true, y_pred, labels=POLARITIES).tolist()},
    }


def tune_threshold(conf: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Pick the confidence threshold maximising macro-F1(confident) x coverage on DEV."""
    from sklearn.metrics import f1_score

    best = {"threshold": 0.0, "objective": -1.0}
    for t in np.round(np.arange(0.34, 0.96, 0.02), 2):
        keep = conf >= t
        if keep.sum() < 10:
            break
        f1 = f1_score(y_true[keep], y_pred[keep], labels=POLARITIES, average="macro", zero_division=0)
        obj = f1 * keep.mean()
        if obj > best["objective"]:
            best = {"threshold": float(t), "objective": round(float(obj), 4),
                    "macro_f1_confident": round(float(f1), 4), "coverage": round(float(keep.mean()), 4)}
    return best


def cohen_kappa(first: pd.DataFrame, second: pd.DataFrame) -> dict:
    """Kappa on aspect presence and on polarity of the shared (review, aspect) pairs."""
    from sklearn.metrics import cohen_kappa_score

    reviews = sorted(set(first["review_id"]) & set(second["review_id"]))
    if not reviews:
        return {"n_reviews": 0}
    # NONE marks a review without aspects; it is not a category. Counting it would score
    # two NONE rows as polarity agreement.
    first = first[~first["aspect_category"].str.lower().isin(["none", ""])]
    second = second[~second["aspect_category"].str.lower().isin(["none", ""])]
    cats = sorted(set(first["aspect_category"]) | set(second["aspect_category"]))
    a_sets = first.groupby("review_id")["aspect_category"].apply(set)
    b_sets = second.groupby("review_id")["aspect_category"].apply(set)
    a = [int(c in a_sets.get(r, set())) for r in reviews for c in cats]
    b = [int(c in b_sets.get(r, set())) for r in reviews for c in cats]
    merged = first.merge(second, on=["review_id", "aspect_category"], suffixes=("_a", "_b"))
    out = {"n_reviews": len(reviews),
           "aspect_presence_kappa": round(float(cohen_kappa_score(a, b)), 4)}
    if len(merged) >= 2:
        out["polarity_kappa"] = round(float(cohen_kappa_score(merged["polarity_a"], merged["polarity_b"])), 4)
        out["polarity_pairs"] = int(len(merged))
    return out


# --------------------------------------------------------------------------
# Proxy checks
# --------------------------------------------------------------------------
def proxy_checks(pred: pd.DataFrame) -> dict:
    out: dict = {}
    both = pred[pred["tf_label"].notna()]
    if len(both):
        out["vader_vs_transformer_agreement"] = round(float((both["vader_label"] == both["tf_label"]).mean()), 4)
        out["vader_vs_transformer_n"] = int(len(both))
    score = pred["label"].map({"positive": 1, "negative": -1, "neutral": 0})
    rv = pred.assign(score=score).dropna(subset=["score"]).groupby("review_id").agg(
        score=("score", "mean"), rating=("rating", "first"))
    polar = rv[(rv["rating"] != 3) & (rv["score"] != 0)]
    if len(polar):
        agree = ((polar["rating"] >= 4) == (polar["score"] > 0)).mean()
        out["review_polarity_vs_stars_agreement"] = round(float(agree), 4)
        out["review_polarity_vs_stars_n"] = int(len(polar))
    out["label_distribution"] = pred["label"].value_counts().to_dict()
    out["label_source"] = pred["label_source"].value_counts().to_dict()
    return out


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def load_gold(path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    gold = pd.read_csv(path, encoding="utf-8-sig")
    gold = gold.dropna(subset=["review_id", "aspect_category"])
    gold["polarity"] = gold["polarity"].astype(str).str.strip().str.lower()
    gold["aspect_category"] = gold["aspect_category"].astype(str).str.strip().str.lower()
    return gold


def evaluate(pred: pd.DataFrame) -> dict:
    metrics: dict = {"proxy_checks": proxy_checks(pred)}
    gold = load_gold(config.ANNOTATIONS_FILE)
    silver = load_gold(config.ANNOTATIONS_LLM_FILE)
    second = load_gold(config.ANNOTATIONS_SECOND_FILE)
    metrics["gold"] = None if gold is None else score_against(gold, pred, second, save_threshold=True)
    metrics["silver"] = None if silver is None else score_against(silver, pred, second, save_threshold=False)
    return metrics


def score_against(gold: pd.DataFrame, pred: pd.DataFrame, second: pd.DataFrame | None,
                  save_threshold: bool) -> dict:
    """All metrics of *pred* against one label set (gold or silver)."""
    metrics: dict = {}
    pool = pd.read_csv(config.ANNOTATION_POOL_FILE, encoding="utf-8-sig")[["review_id", "split"]]
    gold = gold.merge(pool, on="review_id", how="left")
    metrics.update(n_reviews=int(gold["review_id"].nunique()), n_rows=int(len(gold)))
    metrics["aspect_detection"] = aspect_detection_scores(gold, pred)
    if "match" in pred:
        lexicon = pred[pred["match"] == "lexicon"]
        metrics["aspect_detection_lexicon_only"] = aspect_detection_scores(gold, lexicon)["micro"]

    # one prediction per (review, aspect): the most confident / most frequent label
    pr = pred.sort_values("tf_conf", ascending=False).drop_duplicates(["review_id", "aspect_category"])
    pairs = gold[gold["polarity"].isin(POLARITIES)].merge(
        pr[["review_id", "aspect_category", "label", "vader_label", "tf_label", "tf_conf"]],
        on=["review_id", "aspect_category"], how="inner")

    dev = pairs[(pairs["split"] == "dev") & pairs["tf_label"].notna()]
    if len(dev) >= 10:
        tuned = tune_threshold(dev["tf_conf"].to_numpy(), dev["polarity"].to_numpy(), dev["tf_label"].to_numpy())
        if save_threshold:
            config.THRESHOLD_FILE.write_text(str(tuned["threshold"]))
        metrics["threshold_tuning_dev"] = tuned
    for split in ("dev", "test"):
        part = pairs[pairs["split"] == split]
        res = {"vader": sentiment_scores(part["polarity"], part["vader_label"])}
        tf = part[part["tf_label"].notna()]
        res["transformer"] = sentiment_scores(tf["polarity"], tf["tf_label"])
        confident = part[part["label"] != "uncertain"]
        res["final_confident_only"] = sentiment_scores(confident["polarity"], confident["label"])
        res["final_coverage"] = round(len(confident) / len(part), 4) if len(part) else None
        metrics[split] = res

    if second is not None:
        metrics["agreement"] = cohen_kappa(gold, second)
    return metrics


def _score_lines(g: dict, agreement_title: str) -> list[str]:
    ad = g["aspect_detection"]["micro"]
    lines = [f"Labelled reviews: {g['n_reviews']} ({g['n_rows']} rows).", "",
             f"- Aspect detection, hybrid (micro): P {ad['precision']}, R {ad['recall']}, F1 {ad['f1']}."]
    if lex := g.get("aspect_detection_lexicon_only"):
        lines.append(f"- Aspect detection, lexicon only (micro): P {lex['precision']}, R {lex['recall']}, "
                     f"F1 {lex['f1']}.")
    if "threshold_tuning_dev" in g:
        lines.append(f"- Best uncertainty threshold on DEV: {g['threshold_tuning_dev']}")
    if "agreement" in g:
        lines.append(f"- {agreement_title}: {g['agreement']}")
    lines.append("")
    for split in ("dev", "test"):
        lines += [f"### {split.upper()}", ""]
        for model, res in g[split].items():
            if isinstance(res, dict) and res.get("n"):
                lines.append(f"- {model}: n={res['n']}, accuracy {res['accuracy']}, "
                             f"macro F1 {res['macro_f1']}, weighted F1 {res['weighted_f1']}")
        lines.append("")
    return lines


def write_report(m: dict, path) -> None:
    lines = ["# Evaluation report", ""]
    if m.get("gold") is None:
        lines += ["## Gold evaluation", "",
                  f"**Not available yet.** `{config.ANNOTATIONS_FILE.relative_to(config.PROJECT_ROOT)}` does "
                  "not exist. Annotate the pool in `data/annotated/annotation_pool.csv` following "
                  "`docs/annotation_guide.md`, save the result with the columns of `annotations_TEMPLATE.csv`, "
                  "then re-run `python -m src.evaluation` and `python -m src.sentiment_classifier`.",
                  "", "No accuracy figure may be reported until then.", ""]
    else:
        lines += ["## Gold evaluation", ""] + _score_lines(m["gold"], "Inter-annotator agreement")
    if m.get("silver"):
        lines += ["## Silver evaluation (LLM-drafted labels, not accuracy)", "",
                  "Labels: `data/annotated/annotations_llm_draft.csv`, drafted by an LLM and not yet "
                  "confirmed by a human. The numbers show agreement with another model. Do not report "
                  "them as accuracy. The uncertainty threshold is not tuned on them.", ""]
        lines += _score_lines(m["silver"], "LLM draft vs second-annotator file (not human agreement)")
    p = m["proxy_checks"]
    lines += ["## Proxy checks (not accuracy)", "",
              "These compare the pipeline with signals that are *not* aspect labels. They show plausibility only.", "",
              f"- VADER vs transformer label agreement: {p.get('vader_vs_transformer_agreement')} "
              f"(n={p.get('vader_vs_transformer_n')}).",
              f"- Review-level predicted polarity vs star rating (1-2 vs 4-5): "
              f"{p.get('review_polarity_vs_stars_agreement')} (n={p.get('review_polarity_vs_stars_n')}).",
              f"- Label distribution: {p.get('label_distribution')}.",
              f"- Label source: {p.get('label_source')}.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run() -> int:
    config.ensure_dirs()
    if not config.SENTIMENT_FILE.exists():
        log.error("%s not found. Run `python -m src.sentiment_classifier` first.", config.SENTIMENT_FILE)
        return 1
    pred = pd.read_parquet(config.SENTIMENT_FILE)
    metrics = evaluate(pred)
    (config.EVAL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    write_report(metrics, config.EVAL_DIR / "evaluation_report.md")
    log.info("Evaluation written to %s (gold annotations: %s)", config.EVAL_DIR,
             "yes" if metrics.get("gold") else "not yet")
    return 0


if __name__ == "__main__":
    sys.exit(run())
