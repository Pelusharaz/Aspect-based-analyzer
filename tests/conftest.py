"""Shared fixtures: a small synthetic review file shaped like Amazon Reviews 2023.

The data is invented purely to exercise the code (counts, edge cases). No
test result here says anything about real reviews or model quality.
"""
from __future__ import annotations

import gzip
import json
import os
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["ABSA_NO_FILE_LOG"] = "1"  # keep test runs out of outputs/logs

import config  # noqa: E402

POSITIVE = ["The battery life is excellent and the sound quality is great.",
            "I love this, it works well and the price was fair.",
            "Great build quality, the screen is bright and sharp."]
NEGATIVE = ["The battery drains too quickly and it doesn't hold a charge.",
            "Customer support was terrible and the item never worked properly.",
            "It's too expensive and the case feels cheap."]
NEUTRAL = ["It arrived on Tuesday in a plain box with a short cable included.",
           "The device has a small display and two buttons on the side."]


def _ms(year: int, month: int) -> int:
    from datetime import datetime, timezone
    return int(datetime(year, month, 15, tzinfo=timezone.utc).timestamp() * 1000)


def make_records(seed: int = 0) -> list[dict]:
    rnd = random.Random(seed)
    recs: list[dict] = []
    specs = {"PROD_A": 120, "PROD_B": 80, "PROD_C": 10}  # C is too small to qualify
    for asin, n in specs.items():
        for i in range(n):
            year = 2018 + (i % 5)
            sentences = rnd.sample(POSITIVE + NEGATIVE + NEUTRAL, k=3)
            text = " ".join(sentences) + f" Unit number {i} of {asin}."
            recs.append({"rating": float(rnd.choice([1, 2, 3, 4, 5])), "title": f"Title {asin} {i}",
                         "text": text, "asin": asin, "parent_asin": asin, "user_id": f"U{asin}{i}",
                         "timestamp": _ms(year, 1 + i % 12), "helpful_vote": i % 4,
                         "verified_purchase": True})
    return recs


@pytest.fixture()
def records() -> list[dict]:
    return make_records()


@pytest.fixture()
def review_file(tmp_path: Path, records) -> Path:
    """gzip JSONL with a few malformed or incomplete lines mixed in."""
    path = tmp_path / "Synthetic.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
        fh.write("this is not json\n")
        fh.write(json.dumps({"rating": 5.0, "asin": "X", "timestamp": _ms(2020, 1)}) + "\n")  # no text
    return path


@pytest.fixture()
def patched_config(tmp_path: Path, monkeypatch):
    """Redirect every project path into a temporary directory."""
    root = tmp_path / "project"
    mapping = {
        "RAW_DIR": root / "data/raw", "PROCESSED_DIR": root / "data/processed",
        "ANNOTATED_DIR": root / "data/annotated", "MODELS_DIR": root / "models",
        "EDA_DIR": root / "outputs/eda", "FIGURES_DIR": root / "outputs/figures",
        "LOG_DIR": root / "outputs/logs", "PROJECT_ROOT": root,
    }
    for k, v in mapping.items():
        monkeypatch.setattr(config, k, v)
    monkeypatch.setattr(config, "PREFIX_CACHE_FILE", mapping["RAW_DIR"] / "prefix.jsonl.gz")
    monkeypatch.setattr(config, "CANDIDATES_FILE", mapping["EDA_DIR"] / "product_candidates.csv")
    monkeypatch.setattr(config, "SELECTED_PRODUCTS_FILE", mapping["PROCESSED_DIR"] / "selected_products.json")
    monkeypatch.setattr(config, "SAMPLE_RAW_FILE", mapping["RAW_DIR"] / "reviews_sample.parquet")
    monkeypatch.setattr(config, "CLEAN_FILE", mapping["PROCESSED_DIR"] / "reviews_clean.parquet")
    monkeypatch.setattr(config, "SENTENCES_FILE", mapping["PROCESSED_DIR"] / "sentences.parquet")
    monkeypatch.setattr(config, "CLEANING_REPORT_FILE", mapping["PROCESSED_DIR"] / "cleaning_report.json")
    monkeypatch.setattr(config, "ANNOTATION_POOL_FILE", mapping["ANNOTATED_DIR"] / "annotation_pool.csv")
    monkeypatch.setattr(config, "ANNOTATION_OVERLAP_FILE", mapping["ANNOTATED_DIR"] / "overlap.csv")
    monkeypatch.setattr(config, "EXCLUDED_IDS_FILE", mapping["ANNOTATED_DIR"] / "ids.txt")
    monkeypatch.setattr(config, "MIN_REVIEWS_PER_PRODUCT", 50)
    monkeypatch.setattr(config, "MIN_SPAN_YEARS", 3.0)
    monkeypatch.setattr(config, "N_PRODUCTS", 2)
    monkeypatch.setattr(config, "TARGET_MAX_REVIEWS", 150)
    monkeypatch.setattr(config, "ANNOTATION_SAMPLE_SIZE", 50)
    monkeypatch.setattr(config, "ANNOTATION_OVERLAP_SIZE", 10)
    import src.eda as eda
    monkeypatch.setattr(eda, "FIG_DIR", mapping["FIGURES_DIR"] / "eda")
    config.ensure_dirs()
    return config
