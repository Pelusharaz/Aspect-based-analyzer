"""Central configuration for the aspect-based sentiment analysis project.

Every path is relative to this file, so the project runs unchanged on
Windows, Linux, macOS and Google Colab. Override any value with an
environment variable of the same name prefixed with ``ABSA_`` (for example
``ABSA_CATEGORY=Cell_Phones_and_Accessories``).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# Directories
# --------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ANNOTATED_DIR = DATA_DIR / "annotated"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EDA_DIR = OUTPUTS_DIR / "eda"
FIGURES_DIR = OUTPUTS_DIR / "figures"
LOG_DIR = OUTPUTS_DIR / "logs"


def _env(name: str, default, cast=str):
    """Read ``ABSA_<name>`` from the environment, falling back to *default*."""
    raw = os.environ.get(f"ABSA_{name}")
    return default if raw is None else cast(raw)


# --------------------------------------------------------------------------
# Dataset: Amazon Reviews 2023 (McAuley Lab), raw per-category JSONL files
# Source page: https://amazon-reviews-2023.github.io/
# The URL templates below were read from that page on 2026-11-25. If the
# host moves the files, only these two lines need to change.
# --------------------------------------------------------------------------
CATEGORY = _env("CATEGORY", "Electronics")
REVIEW_URL_TEMPLATE = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
    "review_categories/{category}.jsonl.gz"
)

# The category file is far too large to download in full (the dataset page
# lists 43.9M ratings for Electronics). We stream only the first N review
# lines and stop, so the transfer ends early. This is a documented sampling
# decision; see docs/dataset_documentation.md.
MAX_LINES_SCAN = _env("MAX_LINES_SCAN", 3_000_000, int)

# --------------------------------------------------------------------------
# Product-focused sampling
# --------------------------------------------------------------------------
MIN_REVIEWS_PER_PRODUCT = _env("MIN_REVIEWS_PER_PRODUCT", 1_000, int)
MIN_SPAN_YEARS = _env("MIN_SPAN_YEARS", 3.0, float)
N_PRODUCTS = _env("N_PRODUCTS", 10, int)
TARGET_MAX_REVIEWS = _env("TARGET_MAX_REVIEWS", 40_000, int)
N_CANDIDATES_REPORTED = 50

# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
MIN_REVIEW_CHARS = 20
MIN_REVIEW_WORDS = 4
KEEP_LANGUAGE = "en"
# Words that must survive stopword removal because they carry polarity.
NEGATION_WORDS = frozenset(
    {
        "no", "not", "nor", "never", "none", "nobody", "nothing", "neither",
        "nowhere", "cannot", "without", "n't", "hardly", "barely", "scarcely",
    }
)

# --------------------------------------------------------------------------
# Annotation sample (evaluation only; never used for training or tuning)
# --------------------------------------------------------------------------
ANNOTATION_SAMPLE_SIZE = _env("ANNOTATION_SAMPLE_SIZE", 400, int)
ANNOTATION_OVERLAP_SIZE = _env("ANNOTATION_OVERLAP_SIZE", 100, int)
ANNOTATION_DEV_FRACTION = 0.5  # half for tuning thresholds, half held-out test

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
RANDOM_SEED = _env("RANDOM_SEED", 42, int)

# --------------------------------------------------------------------------
# Output file names (kept here so notebooks and src agree)
# --------------------------------------------------------------------------
PREFIX_CACHE_FILE = RAW_DIR / f"{CATEGORY}_prefix_{MAX_LINES_SCAN}.jsonl.gz"
CANDIDATES_FILE = EDA_DIR / "product_candidates.csv"
SELECTED_PRODUCTS_FILE = PROCESSED_DIR / "selected_products.json"
SAMPLE_RAW_FILE = RAW_DIR / "reviews_sample.parquet"
CLEAN_FILE = PROCESSED_DIR / "reviews_clean.parquet"
SENTENCES_FILE = PROCESSED_DIR / "sentences.parquet"
CLEANING_REPORT_FILE = PROCESSED_DIR / "cleaning_report.json"
ANNOTATION_POOL_FILE = ANNOTATED_DIR / "annotation_pool.csv"
ANNOTATION_OVERLAP_FILE = ANNOTATED_DIR / "annotation_overlap_second_annotator.csv"
EXCLUDED_IDS_FILE = ANNOTATED_DIR / "annotated_review_ids.txt"
# Your finished annotations (one row per review x aspect, columns as in
# annotations_TEMPLATE.csv) and the second annotator's file for the overlap.
ANNOTATIONS_FILE = ANNOTATED_DIR / "annotations.csv"
ANNOTATIONS_SECOND_FILE = ANNOTATED_DIR / "annotations_second_annotator.csv"
# LLM-drafted labels: a starting point for the human annotator, never gold.
ANNOTATIONS_LLM_FILE = ANNOTATED_DIR / "annotations_llm_draft.csv"

# --------------------------------------------------------------------------
# Phases 3-5: models and outputs
# --------------------------------------------------------------------------
# Topic modelling runs on a seeded sample of sentences (CPU budget).
TOPIC_MAX_SENTENCES = _env("TOPIC_MAX_SENTENCES", 30_000, int)
N_TOPICS_LDA = _env("N_TOPICS_LDA", 15, int)
# Transformer sentiment inference is the slowest step on a CPU: about
# 3-5 aspect mentions per second on a 4-thread laptop. VADER labels every mention regardless.
MAX_TRANSFORMER = _env("MAX_TRANSFORMER", 3_000, int)  # raise on a GPU (see README)
# Temporal analysis: buckets with fewer mentions are flagged, not plotted.
MIN_BUCKET_MENTIONS = _env("MIN_BUCKET_MENTIONS", 30, int)

TOPICS_DIR = OUTPUTS_DIR / "topics"
TEMPORAL_DIR = OUTPUTS_DIR / "temporal"
EVAL_DIR = OUTPUTS_DIR / "evaluation"
ASPECTS_FILE = PROCESSED_DIR / "aspect_mentions.parquet"
SENTIMENT_FILE = PROCESSED_DIR / "aspect_sentiment.parquet"
THRESHOLD_FILE = MODELS_DIR / "uncertainty_threshold.txt"


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to."""
    for d in (RAW_DIR, PROCESSED_DIR, ANNOTATED_DIR, MODELS_DIR, EDA_DIR,
              FIGURES_DIR, LOG_DIR, TOPICS_DIR, TEMPORAL_DIR, EVAL_DIR):
        d.mkdir(parents=True, exist_ok=True)
