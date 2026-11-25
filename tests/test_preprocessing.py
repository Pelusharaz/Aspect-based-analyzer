import pandas as pd
import pytest

from src import preprocessing as pp


def test_html_urls_and_whitespace_are_cleaned():
    raw = "Great phone!<br /><br />See http://x.com/a?b=1 or www.example.org  now &amp; later"
    out = pp.clean_text_light(raw)
    assert "<br" not in out and "http" not in out and "www" not in out
    assert "&" in out and "  " not in out


def test_light_cleaning_keeps_case_punctuation_and_negation():
    out = pp.clean_text_light("NOT good!!! It doesn’t work :(")
    assert "NOT good!!!" in out
    assert "doesn't work :(" in out


@pytest.mark.parametrize("src,expected", [
    ("it doesn't work", "it does not work"),
    ("I can't use it", "I cannot use it"),
    ("they won't ship", "they will not ship"),
    ("we've tried", "we have tried"),
    ("it's great", "it's great"),   # possessive/is 's left alone
])
def test_contraction_expansion_makes_negation_explicit(src, expected):
    assert pp.expand_contractions(src) == expected


def test_stopword_removal_preserves_negations_and_contrast():
    tokens = pp.tokenise("the camera is not good but the battery is very bad")
    for keep in ("not", "but", "very"):
        assert keep in tokens
    assert "the" not in tokens and "is" not in tokens


def test_never_works_survives_full_normalisation():
    text = pp.normalise_for_classical(pp.clean_text_light("It NEVER works and doesn't charge"))
    tokens = pp.tokenise(text)
    assert "never" in tokens and "not" in tokens


def test_is_english_flags_foreign_text():
    assert pp.is_english("This is a really good product and it works well for me.")
    assert not pp.is_english("Este producto es muy bueno y funciona perfectamente para mi casa")


def test_very_short_text_is_not_rejected_by_language_filter():
    assert pp.is_english("ok")


def test_sentence_splitting_handles_common_cases():
    sents = pp.split_sentences("The camera is excellent. But the battery drains fast! Is it worth it? Yes.")
    assert len(sents) >= 3
    assert sents[0].startswith("The camera")


def _raw_frame():
    ts = pd.Timestamp("2021-05-01", tz="UTC")
    rows = [
        ("r1", "P", 5.0, "The battery life is great and the sound is really good for the price.", ts),
        ("r2", "P", 1.0, "The battery life is great and the sound is really good for the price!", ts),  # dup after normalisation? no: punctuation differs
        ("r3", "P", 4.0, "THE battery life is great and the sound is really good for the price!", ts),  # dup of r2 (case)
        ("r4", "P", 3.0, "ok", ts),                                                                      # too short
        ("r5", "P", 5.0, "Este producto es muy bueno y funciona perfectamente para mi casa y mi familia", ts),
        ("r6", "P", 2.0, "<p>It doesn't hold a charge.<br/>Support was terrible and never replied.</p>", ts),
        ("r7", "P", 9.0, "Invalid rating but long enough text to pass every other filter here", ts),
        ("r8", "P", 4.0, None, ts),
    ]
    return pd.DataFrame(rows, columns=["review_id", "parent_asin", "rating", "text", "timestamp"])


def test_clean_dataframe_audit_trail():
    clean, report = pp.clean_dataframe(_raw_frame())
    ids = set(clean.review_id)
    assert "r4" not in ids            # too short
    assert "r5" not in ids            # non-English
    assert "r7" not in ids            # invalid rating
    assert "r8" not in ids            # missing text
    assert "r3" not in ids and "r2" in ids  # duplicate removed, first kept
    assert "r6" in ids
    assert report["input_rows"] == 8
    assert report["output_rows"] == len(clean)
    assert sum(s["removed"] for s in report["steps"]) == 8 - len(clean)
    assert {"text_clean", "text_norm", "n_words", "year", "year_month"} <= set(clean.columns)
    assert "<p>" not in clean.loc[clean.review_id == "r6", "text_clean"].iloc[0]


def test_explode_sentences_keeps_ids():
    clean, _ = pp.clean_dataframe(_raw_frame())
    sents = pp.explode_sentences(clean)
    assert set(sents.review_id) <= set(clean.review_id)
    assert (sents.groupby("review_id").sent_idx.min() == 0).all()


def test_full_cli_run(review_file, patched_config):
    from src import data_loader as dl
    dl.main(["scan", "--source", str(review_file)])
    dl.main(["extract", "--source", str(review_file)])
    assert pp.run() == 0
    assert patched_config.CLEAN_FILE.exists() and patched_config.SENTENCES_FILE.exists()
    assert patched_config.CLEANING_REPORT_FILE.exists()


def test_run_without_input_returns_error(patched_config):
    assert pp.run() == 1
