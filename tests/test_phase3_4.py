"""Tests for Phases 3-4 on invented data. No model download is needed:
the transformer and embeddings are bypassed (max_transformer=0, lexicon method)."""
import numpy as np
import pandas as pd
import config
import pytest

from src import aspect_extractor as ae
from src import evaluation as ev
from src import sentiment_classifier as sc
from src import temporal_analysis as ta
from src import topic_model as tm


def _sentences():
    sents = ["The battery life is excellent.", "The sound quality is poor and the bass is weak.",
             "Customer service never replied to my emails.", "It arrived on Tuesday.",
             "The price was a great deal.", "The Bluetooth connection keeps dropping."]
    return pd.DataFrame({"review_id": [f"r{i}" for i in range(len(sents))], "parent_asin": "P1",
                         "rating": [5, 2, 1, 3, 5, 2],
                         "timestamp": pd.to_datetime(["2020-01-15"] * len(sents), utc=True),
                         "sent_idx": 0, "sentence": sents})


# ---------------------------------------------------------------- aspects
def test_multiword_seed_beats_single_word():
    assert ae.match_lexicon(["sound", "quality"]) == "sound"
    assert ae.match_lexicon(["build", "quality"]) == "build_quality"
    assert ae.match_lexicon(["battery"]) == "battery"
    assert ae.match_lexicon(["tuesday"]) is None


def test_lexicon_extraction_finds_expected_categories():
    out = ae.extract_aspects(_sentences(), method="lexicon")
    found = set(zip(out["review_id"], out["aspect_category"]))
    assert ("r0", "battery") in found
    assert ("r1", "sound") in found
    assert ("r2", "customer_support") in found
    assert ("r4", "price_value") in found
    assert ("r5", "connectivity") in found
    assert not (out["review_id"] == "r3").any() or set(out.loc[out.review_id == "r3", "aspect_category"]) <= {"shipping_packaging"}
    assert not out.duplicated(["review_id", "sent_idx", "aspect_category"]).any()


# ---------------------------------------------------------------- sentiment
def test_aspect_window_stops_at_contrast():
    s = "The screen is gorgeous but the battery is terrible"
    assert "terrible" not in sc.aspect_window(s, "screen")
    assert "gorgeous" not in sc.aspect_window(s, "battery")


def test_vader_only_classification():
    mentions = ae.extract_aspects(_sentences(), method="lexicon")
    out = sc.classify(mentions, max_transformer=0, seed=0)
    assert (out["label_source"] == "vader").all()
    lab = dict(zip(zip(out.review_id, out.aspect_category), out.label))
    assert lab[("r0", "battery")] == "positive"
    assert lab[("r1", "sound")] == "negative"


def test_threshold_marks_low_confidence_uncertain():
    assert sc.apply_threshold(["positive", "negative"], [0.9, 0.4], 0.6) == ["positive", "uncertain"]


# ---------------------------------------------------------------- topics
def test_npmi_and_diversity():
    docs = [["battery", "life"]] * 20 + [["sound", "bass"]] * 20
    good = tm.npmi_coherence([["battery", "life"], ["sound", "bass"]], docs, top_n=2)
    bad = tm.npmi_coherence([["battery", "bass"]], docs, top_n=2)
    assert all(g > 0.9 for g in good) and bad[0] == -1.0
    assert tm.topic_diversity([["a", "b"], ["a", "c"]], top_n=2) == 0.75


# ---------------------------------------------------------------- temporal
def test_wilson_interval_contains_proportion():
    lo, hi = ta.wilson_interval([5, 50], [10, 100])
    assert np.all(lo < 0.5) and np.all(hi > 0.5)
    assert (hi[1] - lo[1]) < (hi[0] - lo[0])  # more data, narrower interval


def test_aggregate_flags_small_buckets():
    n = 40
    m = pd.DataFrame({"aspect_category": "battery",
                      "timestamp": pd.to_datetime(["2020-01-10"] * n + ["2020-04-10"] * 5, utc=True),
                      "label": ["positive"] * 30 + ["negative"] * 10 + ["negative"] * 5})
    t = ta.aggregate(m, "Q", min_n=30)
    assert list(t["reliable"]) == [True, False]
    assert t.loc[0, "share_pos"] == pytest.approx(0.75)


# ---------------------------------------------------------------- evaluation
def test_aspect_detection_scores():
    gold = pd.DataFrame({"review_id": ["a", "a", "b"], "aspect_category": ["battery", "price_value", "battery"]})
    pred = pd.DataFrame({"review_id": ["a", "b", "b", "z"],
                         "aspect_category": ["battery", "battery", "display", "battery"]})
    micro = ev.aspect_detection_scores(gold, pred)["micro"]
    assert micro["tp"] == 2 and micro["precision"] == pytest.approx(2 / 3, abs=1e-3) and micro["recall"] == pytest.approx(2 / 3, abs=1e-3)


def test_sentiment_scores_perfect():
    y = ["positive", "negative", "neutral", "positive"]
    res = ev.sentiment_scores(y, y)
    assert res["accuracy"] == 1.0 and res["macro_f1"] == 1.0


def test_kappa_identical_annotators():
    a = pd.DataFrame({"review_id": ["x", "x", "y"], "aspect_category": ["battery", "display", "battery"],
                      "polarity": ["positive", "negative", "neutral"]})
    k = ev.cohen_kappa(a, a.copy())
    assert k["aspect_presence_kappa"] == 1.0 and k["polarity_kappa"] == 1.0


def test_kappa_ignores_shared_none_rows():
    a = pd.DataFrame({"review_id": ["x", "y"], "aspect_category": ["battery", "none"],
                      "polarity": ["positive", "nan"]})
    assert "polarity_kappa" not in ev.cohen_kappa(a, a.copy())


def test_silver_scoring_never_writes_threshold(tmp_path, monkeypatch):
    ids = [f"r{i}" for i in range(20)]
    pool = tmp_path / "pool.csv"
    pd.DataFrame({"review_id": ids, "split": "dev"}).to_csv(pool, index=False)
    monkeypatch.setattr(config, "ANNOTATION_POOL_FILE", pool)
    monkeypatch.setattr(config, "THRESHOLD_FILE", tmp_path / "t.txt")
    lab = pd.DataFrame({"review_id": ids, "aspect_category": "battery", "polarity": "positive"})
    pred = lab.assign(label="positive", vader_label="positive", tf_label="positive", tf_conf=0.9)
    ev.score_against(lab, pred, None, save_threshold=False)
    assert not config.THRESHOLD_FILE.exists()
    ev.score_against(lab, pred, None, save_threshold=True)
    assert config.THRESHOLD_FILE.exists()
