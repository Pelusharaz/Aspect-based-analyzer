"""Draw the manual-annotation sample used for evaluation.

The annotated reviews are an evaluation set. They must never be used for
training, hyper-parameter tuning or threshold tuning, except for the
dedicated *dev* half, which may be used to tune confidence thresholds. The
review ids are written to ``data/annotated/annotated_review_ids.txt`` so
later phases can exclude them with :func:`exclude_annotated`.

Sampling rules (documented here because the report must justify them):

* Stratified by star rating with equal allocation per star, so rare 2-3
  star reviews, which contain the hardest mixed-sentiment cases, are not
  drowned out by the 5-star majority. Star ratings are used only for
  stratification, never as labels.
* Reviews longer than ``MAX_WORDS`` are excluded to keep annotation
  tractable; this is a known bias towards shorter reviews.
* A random subset of ``ANNOTATION_OVERLAP_SIZE`` reviews goes to a second
  annotator (rating hidden) for inter-annotator agreement.
"""
from __future__ import annotations

import sys

import pandas as pd

import config
from src.utils import get_logger, set_seed

log = get_logger("sampling", config.LOG_DIR / "sampling.log")

MIN_WORDS = 8
MAX_WORDS = 120
ANNOTATION_COLUMNS = ["review_id", "aspect_category", "aspect_span", "polarity", "notes"]


def draw_annotation_pool(clean: pd.DataFrame, size: int, overlap: int, seed: int,
                         dev_fraction: float = config.ANNOTATION_DEV_FRACTION) -> pd.DataFrame:
    """Return a stratified annotation pool with ``split`` and ``overlap`` columns."""
    if overlap > size:
        raise ValueError("overlap cannot exceed the pool size")
    eligible = clean[clean["n_words"].between(MIN_WORDS, MAX_WORDS)]
    if eligible.empty:
        raise ValueError("No review has between %d and %d words." % (MIN_WORDS, MAX_WORDS))

    stars = sorted(eligible["rating"].round().astype(int).unique())
    base, extra = divmod(size, len(stars))
    quotas = {s: base + (1 if i < extra else 0) for i, s in enumerate(stars)}

    parts = []
    shortfall = 0
    for star in stars:
        grp = eligible[eligible["rating"].round().astype(int) == star]
        take = min(quotas[star], len(grp))
        shortfall += quotas[star] - take
        parts.append(grp.sample(n=take, random_state=seed))
    pool = pd.concat(parts)
    if shortfall:  # top up from whatever is left so the pool still reaches *size*
        rest = eligible.drop(pool.index)
        pool = pd.concat([pool, rest.sample(n=min(shortfall, len(rest)), random_state=seed)])
        log.warning("Some rating groups were smaller than their quota; topped up %d reviews at random",
                    shortfall)

    pool = pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # shuffle
    pool["annotation_order"] = range(1, len(pool) + 1)
    # Interleave dev/test along the shuffled order so that annotating only the first
    # N items (if time runs out) still yields a balanced dev/test split.
    pool["split"] = ["dev" if int((i + 1) * dev_fraction) > int(i * dev_fraction) else "test"
                     for i in range(len(pool))]
    pool["overlap"] = False
    pool.loc[pool.sample(n=min(overlap, len(pool)), random_state=seed).index, "overlap"] = True
    keep = ["annotation_order", "review_id", "parent_asin", "rating", "timestamp", "split",
            "overlap", "text_clean"]
    return pool[keep].rename(columns={"text_clean": "text"})


def exclude_annotated(df: pd.DataFrame, ids_file=None) -> pd.DataFrame:
    """Drop annotated reviews from *df* (use before any training or tuning)."""
    ids_file = ids_file or config.EXCLUDED_IDS_FILE  # read at call time, not import time
    if not ids_file.exists():
        log.warning("%s not found; nothing excluded", ids_file)
        return df
    ids = set(ids_file.read_text(encoding="utf-8").split())
    return df[~df["review_id"].isin(ids)]


def run() -> int:
    config.ensure_dirs()
    set_seed(config.RANDOM_SEED)
    if not config.CLEAN_FILE.exists():
        log.error("%s not found. Run `python -m src.preprocessing` first.", config.CLEAN_FILE)
        return 1
    if config.ANNOTATION_POOL_FILE.exists():
        log.error("%s already exists. Delete it deliberately if you want a new sample "
                  "(re-drawing after annotation has started would break the evaluation set).",
                  config.ANNOTATION_POOL_FILE)
        return 1
    clean = pd.read_parquet(config.CLEAN_FILE)
    pool = draw_annotation_pool(clean, config.ANNOTATION_SAMPLE_SIZE,
                                config.ANNOTATION_OVERLAP_SIZE, config.RANDOM_SEED)
    pool.to_csv(config.ANNOTATION_POOL_FILE, index=False, encoding="utf-8-sig")
    # second annotator sees the text only: no rating, no split, no hint of the first annotator's work
    second = pool.loc[pool["overlap"], ["review_id", "text"]]
    second.to_csv(config.ANNOTATION_OVERLAP_FILE, index=False, encoding="utf-8-sig")
    config.EXCLUDED_IDS_FILE.write_text("\n".join(pool["review_id"]), encoding="utf-8")
    template = config.ANNOTATED_DIR / "annotations_TEMPLATE.csv"
    pd.DataFrame(columns=ANNOTATION_COLUMNS).to_csv(template, index=False, encoding="utf-8-sig")
    log.info("Annotation pool: %d reviews (%d dev / %d test), %d overlap items for the second annotator",
             len(pool), (pool.split == "dev").sum(), (pool.split == "test").sum(), pool.overlap.sum())
    return 0


if __name__ == "__main__":
    sys.exit(run())
