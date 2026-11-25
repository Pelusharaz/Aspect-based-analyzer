import json

import pandas as pd
import pytest

from src import data_loader as dl


def test_timestamp_units_are_detected():
    ms = dl._to_datetime(1634275259292)
    sec = dl._to_datetime(1634275259)
    assert ms.floor("s") == sec   # same instant, millisecond part aside
    assert ms.year == sec.year == 2021


def test_timestamp_invalid_values():
    assert dl._to_datetime(None) is None
    assert dl._to_datetime("abc") is None
    assert dl._to_datetime(-5) is None


def test_normalise_accepts_alternative_field_names():
    rec = {"rating": "4.0", "text": "good", "asin": "A1", "sort_timestamp": 1634275259292,
           "helpful_votes": 3, "user_id": "u"}
    out = dl.normalise_review(rec)
    assert out["parent_asin"] == "A1"          # falls back to asin
    assert out["helpful_vote"] == 3
    assert out["rating"] == 4.0


@pytest.mark.parametrize("bad", [
    {"rating": 5, "asin": "A", "timestamp": 1634275259292},                      # no text
    {"rating": 5, "text": "  ", "asin": "A", "timestamp": 1634275259292},        # blank text
    {"text": "x", "asin": "A", "timestamp": 1634275259292},                      # no rating
    {"rating": 5, "text": "x", "asin": "A"},                                     # no timestamp
    {"rating": 5, "text": "x", "timestamp": 1634275259292},                      # no product id
])
def test_normalise_rejects_incomplete_records(bad):
    assert dl.normalise_review(bad) is None


def test_review_id_is_stable():
    rec = {"rating": 5, "text": "great", "asin": "A", "user_id": "u", "timestamp": 1634275259292}
    assert dl.normalise_review(rec)["review_id"] == dl.normalise_review(dict(rec))["review_id"]


def test_iter_reviews_skips_bad_lines(review_file, records):
    reviews = list(dl.iter_reviews(review_file))
    assert len(reviews) == len(records)  # the two bad lines are dropped


def test_max_lines_stops_early(review_file):
    assert len(list(dl.iter_raw_lines(review_file, max_lines=7))) == 7


@pytest.fixture()
def http_url(review_file, monkeypatch):
    """Serve the synthetic file from a throw-away local web server."""
    import functools
    import http.server
    import threading

    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):  # keep test output clean
            pass

    handler = functools.partial(Quiet, directory=str(review_file.parent))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/{review_file.name}"
    server.shutdown()


def test_http_streaming_reads_and_stops_early(http_url, records):
    assert len(list(dl.iter_reviews(http_url))) == len(records)
    assert len(list(dl.iter_raw_lines(http_url, max_lines=5))) == 5


def test_http_error_is_raised(http_url):
    import requests

    with pytest.raises(requests.HTTPError):
        list(dl.iter_raw_lines(http_url.replace("Synthetic", "Missing"), 5))


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(dl.iter_raw_lines(tmp_path / "nope.jsonl.gz"))


def test_scan_prefix_counts_and_cache(review_file, tmp_path):
    cache = tmp_path / "cache" / "prefix.jsonl.gz"
    result = dl.scan_prefix(review_file, max_lines=10_000, cache_path=cache)
    assert cache.exists() and not cache.with_suffix(".gz.part").exists()
    assert result["stats"]["PROD_A"][0] == 120
    assert result["stats"]["PROD_B"][0] == 80
    assert result["n_bad"] == 2
    assert result["n_kept"] == 210


def test_candidate_table_applies_thresholds(review_file, tmp_path):
    cache = tmp_path / "prefix.jsonl.gz"
    stats = dl.scan_prefix(review_file, 10_000, cache)["stats"]
    table = dl.build_candidate_table(stats, cache, min_reviews=50, min_span_years=3.0, top_k=10)
    assert list(table.parent_asin) == ["PROD_A", "PROD_B"]  # PROD_C has only 10 reviews
    assert (table.span_years >= 3).all()
    assert table.loc[0, "sample_titles"].startswith("Title PROD_A")
    assert table.loc[0, "frequent_terms"]


def test_candidate_fallback_when_nothing_qualifies(review_file, tmp_path):
    cache = tmp_path / "prefix.jsonl.gz"
    stats = dl.scan_prefix(review_file, 10_000, cache)["stats"]
    table = dl.build_candidate_table(stats, cache, min_reviews=10_000, min_span_years=3.0, top_k=5)
    assert len(table) == 3  # falls back to ranking everything, with a logged warning


def test_select_products_raises_if_none_eligible():
    cands = pd.DataFrame({"parent_asin": ["A"], "n_reviews": [5], "span_years": [1.0]})
    with pytest.raises(ValueError):
        dl.select_products(cands, 3, min_reviews=100, min_span_years=3)


def test_extract_caps_per_product(review_file):
    df = dl.extract_reviews(review_file, ["PROD_A", "PROD_B"], per_product_cap=60, seed=1)
    counts = df.groupby("parent_asin").size()
    assert counts["PROD_A"] == 60 and counts["PROD_B"] == 60
    assert df["timestamp"].is_monotonic_increasing
    assert df["review_id"].is_unique


def test_extract_is_reproducible(review_file):
    a = dl.extract_reviews(review_file, ["PROD_A"], 30, seed=7)
    b = dl.extract_reviews(review_file, ["PROD_A"], 30, seed=7)
    assert list(a.review_id) == list(b.review_id)


def test_extract_unknown_product_raises(review_file):
    with pytest.raises(ValueError):
        dl.extract_reviews(review_file, ["NOPE"], 10, seed=1)


def test_cli_scan_then_extract(review_file, patched_config):
    assert dl.main(["scan", "--source", str(review_file)]) == 0
    assert patched_config.CANDIDATES_FILE.exists()
    assert dl.main(["extract", "--source", str(review_file)]) == 0
    df = pd.read_parquet(patched_config.SAMPLE_RAW_FILE)
    prov = json.loads(patched_config.SELECTED_PRODUCTS_FILE.read_text())
    assert prov["selection_mode"] == "automatic"
    assert prov["n_reviews"] == len(df) <= 150
    assert set(prov["parent_asins"]) == {"PROD_A", "PROD_B"}


def test_cli_returns_error_code_on_failure(patched_config, tmp_path):
    assert dl.main(["scan", "--source", str(tmp_path / "missing.jsonl.gz")]) == 1
