"""Data acquisition for Amazon Reviews 2023 (McAuley Lab).

The category files are far too big to download in full, so this module
works in two steps:

1. ``scan``    streams the first ``MAX_LINES_SCAN`` reviews of the category
               file, caches that prefix locally (gzip) and writes a report
               of candidate products (review count, date span, sample
               review titles, frequent terms).
2. ``extract`` selects products (automatically, or from ``--asins`` that
               you chose after reading the report) and writes their reviews
               to a Parquet file.

Both steps accept either an https URL or a local ``.jsonl``/``.jsonl.gz``
path, so they can be tested offline and re-run from the local cache.

Usage (from the project root)::

    python -m src.data_loader scan
    python -m src.data_loader extract                 # automatic selection
    python -m src.data_loader extract --asins B00AAA B00BBB

Sampling caveat: the file is read from its beginning. If that prefix is not
representative of the whole category (for example because the file is
ordered by user or time), the sample inherits that bias. Step 1 of the EDA
checks the date spread of the prefix and reports it.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

import config
from src.utils import get_logger, set_seed

log = get_logger("data_loader", config.LOG_DIR / "data_loader.log")

_MS_THRESHOLD = 1e11  # unix seconds stay below this until the year 5138

_TINY_STOPWORDS = frozenset(
    "the a an and or but if of to in on for with at by from is are was were be been "
    "it its this that these those i me my we you your he she they them his her our "
    "as so very just have has had do does did not no can will would could should "
    "than then there their what which who when where how all any more most some "
    "one two get got also too into out up down over after before about like really "
    "product item amazon bought buy buying purchase purchased use used using".split()
)
_WORD_RE = re.compile(r"[a-z][a-z'\-]{2,}")
_PARENT_RE = re.compile(rb'"parent_asin":\s*"([^"]*)"')


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
@contextmanager
def open_source(source: str | Path):
    """Yield a binary file-like object for a URL or a local path.

    ``.gz`` paths and URLs are decompressed on the fly. Closing the context
    early (for example after ``max_lines``) also ends the HTTP transfer.
    """
    source_str = str(source)
    if source_str.lower().startswith(("http://", "https://")):
        import requests  # imported lazily so offline tests do not need it

        resp = requests.get(source_str, stream=True, timeout=(15, 120))
        try:
            resp.raise_for_status()
            resp.raw.decode_content = False  # we decompress the .gz ourselves
            stream = gzip.GzipFile(fileobj=resp.raw) if source_str.endswith(".gz") else resp.raw
            yield stream
        finally:
            resp.close()
    else:
        path = Path(source_str)
        if not path.exists():
            raise FileNotFoundError(f"Review file not found: {path}")
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as fh:
            yield fh


def _to_datetime(value) -> pd.Timestamp | None:
    """Convert a unix timestamp in seconds or milliseconds to UTC.

    The dataset page describes ``timestamp`` as unix time but its sample
    value has 13 digits (milliseconds), so the unit is detected per value.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0:
        return None
    unit = "ms" if number >= _MS_THRESHOLD else "s"
    try:
        return pd.to_datetime(number, unit=unit, utc=True)
    except (OverflowError, ValueError):
        return None


def normalise_review(rec: dict) -> dict | None:
    """Map one raw JSON record to the project schema, or None if unusable.

    Handles both ``timestamp``/``sort_timestamp`` and
    ``helpful_vote``/``helpful_votes`` because the dataset page shows both
    spellings.
    """
    text = rec.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    ts = _to_datetime(rec.get("timestamp", rec.get("sort_timestamp")))
    if ts is None:
        return None
    try:
        rating = float(rec["rating"])
    except (KeyError, TypeError, ValueError):
        return None
    parent = rec.get("parent_asin") or rec.get("asin")
    if not parent:
        return None
    user = rec.get("user_id") or ""
    key = f"{user}|{parent}|{ts.value}|{text[:64]}"
    return {
        "review_id": hashlib.sha1(key.encode("utf-8")).hexdigest()[:16],
        "parent_asin": str(parent),
        "asin": str(rec.get("asin") or parent),
        "user_id": str(user),
        "rating": rating,
        "title": rec.get("title") if isinstance(rec.get("title"), str) else "",
        "text": text,
        "timestamp": ts,
        "verified_purchase": bool(rec.get("verified_purchase", False)),
        "helpful_vote": int(rec.get("helpful_vote", rec.get("helpful_votes", 0)) or 0),
    }


def iter_raw_lines(source: str | Path, max_lines: int | None = None) -> Iterator[bytes]:
    """Yield raw JSONL byte lines, stopping after *max_lines*."""
    with open_source(source) as fh:
        for i, line in enumerate(fh):
            if max_lines is not None and i >= max_lines:
                return
            yield line


def iter_reviews(source: str | Path, max_lines: int | None = None,
                 asins: set[str] | None = None) -> Iterator[dict]:
    """Yield normalised reviews, skipping and counting malformed lines.

    With *asins*, lines of other products are dropped before normalisation
    (a cheap byte check, then the parsed id), which makes re-reading a
    multi-million-line cache for a handful of products much faster.
    """
    skipped = 0
    wanted_bytes = {a.encode() for a in asins} if asins is not None else None
    for line in iter_raw_lines(source, max_lines):
        if wanted_bytes is not None:
            m = _PARENT_RE.search(line)
            if m is not None and m.group(1) not in wanted_bytes:
                continue  # clearly another product; lines without the field are parsed below
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if asins is not None and isinstance(rec, dict) and \
                (rec.get("parent_asin") or rec.get("asin")) not in asins:
            continue
        norm = normalise_review(rec) if isinstance(rec, dict) else None
        if norm is None:
            skipped += 1
            continue
        yield norm
    if skipped:
        log.warning("Skipped %d malformed or incomplete lines in %s", skipped, source)


# --------------------------------------------------------------------------
# Step 1: scan the prefix and report candidate products
# --------------------------------------------------------------------------
def scan_prefix(source: str | Path, max_lines: int, cache_path: Path) -> dict:
    """Stream the first *max_lines* reviews, cache them, return per-product stats.

    The cache is written to a temporary file and renamed on success, so an
    interrupted download never leaves a truncated cache that looks valid.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".part")
    stats: dict[str, list] = {}  # parent_asin -> [count, min_ts, max_ts]
    n_read = n_kept = n_bad = 0
    log.info("Scanning up to %s lines from %s", f"{max_lines:,}", source)
    try:
        with gzip.open(tmp_path, "wb") as out:
            for line in iter_raw_lines(source, max_lines):
                n_read += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    n_bad += 1
                    continue
                norm = normalise_review(rec) if isinstance(rec, dict) else None
                if norm is None:
                    n_bad += 1
                    continue
                out.write(line if line.endswith(b"\n") else line + b"\n")
                n_kept += 1
                ts = norm["timestamp"].value
                entry = stats.get(norm["parent_asin"])
                if entry is None:
                    stats[norm["parent_asin"]] = [1, ts, ts]
                else:
                    entry[0] += 1
                    entry[1] = min(entry[1], ts)
                    entry[2] = max(entry[2], ts)
                if n_read % 500_000 == 0:
                    log.info("  ... %s lines read, %s products seen", f"{n_read:,}", f"{len(stats):,}")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    tmp_path.replace(cache_path)
    log.info("Scan finished: %s lines read, %s usable, %s skipped, %s products",
             f"{n_read:,}", f"{n_kept:,}", f"{n_bad:,}", f"{len(stats):,}")
    return {"stats": stats, "n_read": n_read, "n_kept": n_kept, "n_bad": n_bad}


def _span_years(first_ns: int, last_ns: int) -> float:
    return (last_ns - first_ns) / (365.25 * 24 * 3600 * 1e9)


def build_candidate_table(stats: dict, cache_path: Path, min_reviews: int,
                          min_span_years: float, top_k: int) -> pd.DataFrame:
    """Rank products and attach sample titles and frequent terms.

    Amazon reviews carry no product name, so the report adds a few review
    titles and the most frequent words per product to help you recognise
    what each product is (earbuds, charger, camera, ...).
    """
    rows = [
        {
            "parent_asin": asin,
            "n_reviews": c,
            "first_review": pd.Timestamp(lo, tz="UTC").date().isoformat(),
            "last_review": pd.Timestamp(hi, tz="UTC").date().isoformat(),
            "span_years": round(_span_years(lo, hi), 2),
        }
        for asin, (c, lo, hi) in stats.items()
    ]
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    eligible = table[(table.n_reviews >= min_reviews) & (table.span_years >= min_span_years)]
    if eligible.empty:
        log.warning("No product has >= %d reviews and >= %.1f years of span; "
                    "falling back to the most-reviewed products. Consider the "
                    "time-windowed variant or a larger MAX_LINES_SCAN.",
                    min_reviews, min_span_years)
        eligible = table
    top = eligible.sort_values("n_reviews", ascending=False).head(top_k).copy()

    wanted = set(top.parent_asin)
    titles: dict[str, list[str]] = {a: [] for a in wanted}
    words: dict[str, Counter] = {a: Counter() for a in wanted}
    for rev in iter_reviews(cache_path, asins=wanted):
        a = rev["parent_asin"]
        if len(titles[a]) < 3 and rev["title"].strip():
            titles[a].append(rev["title"].strip()[:60])
        if sum(words[a].values()) < 20_000:  # bound the work per product
            words[a].update(w for w in _WORD_RE.findall(rev["text"].lower())
                            if w not in _TINY_STOPWORDS)
    top["sample_titles"] = [" | ".join(titles[a]) for a in top.parent_asin]
    top["frequent_terms"] = [", ".join(w for w, _ in words[a].most_common(8)) for a in top.parent_asin]
    return top.reset_index(drop=True)


# --------------------------------------------------------------------------
# Step 2: select products and extract their reviews
# --------------------------------------------------------------------------
def select_products(candidates: pd.DataFrame, n_products: int,
                    min_reviews: int, min_span_years: float) -> list[str]:
    """Pick the most-reviewed eligible products, in report order."""
    eligible = candidates[(candidates.n_reviews >= min_reviews)
                          & (candidates.span_years >= min_span_years)]
    if eligible.empty:
        raise ValueError(
            "No candidate satisfies the review-count and date-span thresholds. "
            "Lower MIN_REVIEWS_PER_PRODUCT / MIN_SPAN_YEARS, raise MAX_LINES_SCAN, "
            "or pass --asins explicitly."
        )
    return eligible.sort_values("n_reviews", ascending=False).head(n_products).parent_asin.tolist()


def extract_reviews(source: str | Path, asins: Iterable[str], per_product_cap: int,
                    seed: int) -> pd.DataFrame:
    """Collect reviews of *asins*, downsampling any product above the cap."""
    wanted = set(asins)
    records = list(iter_reviews(source, asins=wanted))
    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise ValueError("None of the requested products occur in the source file.")
    df = df.drop_duplicates("review_id")
    parts = []
    for asin, grp in df.groupby("parent_asin", sort=False):
        if len(grp) > per_product_cap:
            log.info("Downsampling %s from %d to %d reviews", asin, len(grp), per_product_cap)
            grp = grp.sample(n=per_product_cap, random_state=seed)
        parts.append(grp)
    out = pd.concat(parts, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    return out


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def _cmd_scan(args: argparse.Namespace) -> None:
    config.ensure_dirs()
    source = args.source or config.REVIEW_URL_TEMPLATE.format(category=config.CATEGORY)
    max_lines = args.max_lines or config.MAX_LINES_SCAN
    cache = Path(args.cache) if args.cache else config.PREFIX_CACHE_FILE
    result = scan_prefix(source, max_lines, cache)
    table = build_candidate_table(result["stats"], cache, config.MIN_REVIEWS_PER_PRODUCT,
                                  config.MIN_SPAN_YEARS, config.N_CANDIDATES_REPORTED)
    table.to_csv(config.CANDIDATES_FILE, index=False)
    log.info("Wrote %s (%d candidates). Read it, then run the extract step.",
             config.CANDIDATES_FILE, len(table))
    print(table.head(15).to_string(index=False))


def _cmd_extract(args: argparse.Namespace) -> None:
    config.ensure_dirs()
    set_seed(config.RANDOM_SEED)
    cache = Path(args.cache) if args.cache else config.PREFIX_CACHE_FILE
    if args.asins:
        asins = list(dict.fromkeys(args.asins))
        mode = "manual"
    else:
        candidates = pd.read_csv(config.CANDIDATES_FILE)
        asins = select_products(candidates, config.N_PRODUCTS,
                                config.MIN_REVIEWS_PER_PRODUCT, config.MIN_SPAN_YEARS)
        mode = "automatic"
    cap = max(1, config.TARGET_MAX_REVIEWS // len(asins))
    df = extract_reviews(cache, asins, cap, config.RANDOM_SEED)
    df.to_parquet(config.SAMPLE_RAW_FILE, index=False)
    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "category": config.CATEGORY,
        "source_file": str(args.source or config.REVIEW_URL_TEMPLATE.format(category=config.CATEGORY)),
        "prefix_lines_scanned": config.MAX_LINES_SCAN,
        "selection_mode": mode,
        "parent_asins": asins,
        "per_product_cap": cap,
        "n_reviews": int(len(df)),
        "seed": config.RANDOM_SEED,
        "thresholds": {"min_reviews": config.MIN_REVIEWS_PER_PRODUCT,
                       "min_span_years": config.MIN_SPAN_YEARS},
    }
    config.SELECTED_PRODUCTS_FILE.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    log.info("Wrote %d reviews for %d products to %s", len(df), len(asins), config.SAMPLE_RAW_FILE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="stream the file prefix and report candidate products")
    p_scan.add_argument("--source", help="URL or local .jsonl(.gz); default is the configured category URL")
    p_scan.add_argument("--max-lines", type=int, help="override MAX_LINES_SCAN")
    p_scan.add_argument("--cache", help="override the prefix cache path")
    p_scan.set_defaults(func=_cmd_scan)

    p_ext = sub.add_parser("extract", help="select products and write their reviews to Parquet")
    p_ext.add_argument("--asins", nargs="+", help="parent_asin values to use instead of automatic selection")
    p_ext.add_argument("--source", help="only used to record provenance")
    p_ext.add_argument("--cache", help="override the prefix cache path")
    p_ext.set_defaults(func=_cmd_extract)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:  # report cleanly, keep the traceback in the log
        log.exception("Command failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
