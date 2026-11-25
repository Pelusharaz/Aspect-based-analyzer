"""Exploratory data analysis for the cleaned review sample.

Produces figures in ``outputs/figures/eda``, tables in ``outputs/eda`` and a
Markdown report (``outputs/eda/eda_report.md``) in which every number is
followed by its relevance to the research questions. All values are computed
from the data; nothing is hard-coded except the explanatory sentences.

Usage::

    python -m src.eda                  # EDA of the cleaned sample
    python -m src.eda --check-prefix   # also test how representative the scanned file prefix is
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (servers, Colab, tests)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src.preprocessing import get_stopwords  # noqa: E402
from src.utils import get_logger  # noqa: E402

log = get_logger("eda", config.LOG_DIR / "eda.log")
FIG_DIR = config.FIGURES_DIR / "eda"
MIN_MONTHLY_REVIEWS = 30  # rule of thumb used by the temporal analysis (RQ5)


def _save(fig, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path.relative_to(config.PROJECT_ROOT))


def missing_value_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Missing and empty values per column of the *raw* sample."""
    empty = raw.apply(lambda s: (s.astype(str).str.strip() == "").sum() if s.dtype == object else 0)
    out = pd.DataFrame({"missing": raw.isna().sum(), "empty_string": empty})
    out["missing_pct"] = (100 * out["missing"] / max(len(raw), 1)).round(2)
    return out


def rating_summary(clean: pd.DataFrame) -> dict:
    counts = clean["rating"].round().astype(int).value_counts().sort_index()
    proxy = pd.cut(clean["rating"], [0, 2, 3, 5], labels=["negative (1-2)", "neutral (3)", "positive (4-5)"])
    proxy_counts = proxy.value_counts().reindex(["negative (1-2)", "neutral (3)", "positive (4-5)"])
    return {
        "counts": {int(k): int(v) for k, v in counts.items()},
        "imbalance_ratio_max_over_min": round(float(counts.max() / counts.min()), 2),
        "coarse_proxy_counts": {k: int(v) for k, v in proxy_counts.items()},
        "mean_rating": round(float(clean["rating"].mean()), 3),
    }


def length_summary(clean: pd.DataFrame) -> dict:
    q = clean["n_words"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(1)
    return {"words_p05": q[0.05], "words_p25": q[0.25], "words_median": q[0.5],
            "words_p75": q[0.75], "words_p95": q[0.95], "words_max": int(clean["n_words"].max())}


def top_ngrams(clean: pd.DataFrame, n: int, k: int = 25) -> pd.DataFrame:
    """Most frequent n-grams (stopwords removed, negations kept)."""
    from sklearn.feature_extraction.text import CountVectorizer

    vec = CountVectorizer(ngram_range=(n, n), stop_words=sorted(get_stopwords()),
                          min_df=3, token_pattern=r"[a-z]+(?:'[a-z]+)?")
    try:
        matrix = vec.fit_transform(clean["text_norm"])
    except ValueError:  # empty vocabulary (tiny samples)
        return pd.DataFrame(columns=["ngram", "count"])
    totals = np.asarray(matrix.sum(axis=0)).ravel()
    order = totals.argsort()[::-1][:k]
    terms = vec.get_feature_names_out()
    return pd.DataFrame({"ngram": terms[order], "count": totals[order]})


def monthly_volume(clean: pd.DataFrame) -> pd.DataFrame:
    vol = clean.groupby("year_month").size().rename("n_reviews").reset_index()
    vol["enough_for_trend"] = vol["n_reviews"] >= MIN_MONTHLY_REVIEWS
    return vol


def prefix_year_histogram(cache_path: Path) -> pd.Series:
    """Review count per year over the whole scanned prefix (streams the cache)."""
    import re
    from datetime import datetime, timezone

    from src.data_loader import _MS_THRESHOLD, iter_raw_lines

    # Only the year is needed, so read the timestamp with a regex instead of
    # normalising every line (several times faster on millions of lines).
    ts_re = re.compile(rb'"(?:sort_)?timestamp":\s*(\d+)')
    counts: dict[int, int] = {}
    for line in iter_raw_lines(cache_path):
        m = ts_re.search(line)
        if m is None:
            continue
        value = int(m.group(1))
        seconds = value / 1000 if value >= _MS_THRESHOLD else value
        try:
            year = datetime.fromtimestamp(seconds, tz=timezone.utc).year
        except (OverflowError, OSError, ValueError):
            continue
        counts[year] = counts.get(year, 0) + 1
    return pd.Series(counts).sort_index()


def make_figures(clean: pd.DataFrame, uni: pd.DataFrame, bi: pd.DataFrame, vol: pd.DataFrame) -> dict:
    figs = {}

    fig, ax = plt.subplots(figsize=(5, 3.5))
    counts = clean["rating"].round().astype(int).value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#4C78A8")
    ax.set(xlabel="Star rating", ylabel="Reviews", title="Rating distribution")
    figs["rating_distribution"] = _save(fig, "rating_distribution.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(clean["n_words"].clip(upper=clean["n_words"].quantile(0.99)), bins=50, color="#4C78A8")
    ax.set(xlabel="Words per review (clipped at 99th percentile)", ylabel="Reviews",
           title="Review length distribution")
    figs["length_distribution"] = _save(fig, "length_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, table, title in zip(axes, (uni, bi), ("Top unigrams", "Top bigrams")):
        t = table.head(20).iloc[::-1]
        ax.barh(t["ngram"], t["count"], color="#4C78A8")
        ax.set_title(title)
    figs["top_ngrams"] = _save(fig, "top_ngrams.png")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    x = pd.to_datetime(vol["year_month"] + "-01")
    ax.plot(x, vol["n_reviews"], color="#4C78A8")
    ax.axhline(MIN_MONTHLY_REVIEWS, color="#E45756", ls="--", lw=1,
               label=f"{MIN_MONTHLY_REVIEWS} reviews/month")
    ax.set(xlabel="Month", ylabel="Reviews", title="Review volume over time")
    ax.legend()
    figs["reviews_over_time"] = _save(fig, "reviews_over_time.png")

    try:
        from wordcloud import WordCloud

        wc = WordCloud(width=900, height=450, background_color="white",
                       stopwords=set(get_stopwords()), random_state=config.RANDOM_SEED)
        wc.generate(" ".join(clean["text_norm"].sample(min(len(clean), 20000),
                                                       random_state=config.RANDOM_SEED)))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        figs["wordcloud"] = _save(fig, "wordcloud.png")
    except ImportError:
        log.info("wordcloud not installed; skipping the word cloud")
    return figs


def write_report(summary: dict, figs: dict, path: Path) -> None:
    """Write the Markdown report, pairing each observation with its relevance."""
    s = summary
    lines = [
        "# Exploratory data analysis report", "",
        f"Generated from `{config.CLEAN_FILE.name}`. All numbers are computed from the data.", "",
        "## Sample size", "",
        f"- Reviews after cleaning: **{s['n_reviews']:,}** across **{s['n_products']}** products "
        f"({s['date_min']} to {s['date_max']}).",
        "- *Relevance:* sets the budget for BERTopic, transformer inference and the annotation sample.", "",
        "## Rating distribution and class imbalance", "",
        f"- Counts per star: {s['ratings']['counts']}; max/min ratio **{s['ratings']['imbalance_ratio_max_over_min']}**.",
        f"- Coarse proxy (1-2 / 3 / 4-5): {s['ratings']['coarse_proxy_counts']}.",
        "- *Relevance:* ratings are a stratification variable only, never aspect labels. Strong skew toward "
        "5 stars means negative aspect mentions are rare, so per-class F1 (not accuracy) must be reported "
        "and the annotation sample uses equal allocation per star.", "",
        f"![rating distribution](../{Path(figs['rating_distribution']).as_posix().split('outputs/')[-1]})", "",
        "## Review length", "",
        f"- Words per review: median **{s['length']['words_median']}**, "
        f"5th-95th percentile {s['length']['words_p05']}-{s['length']['words_p95']}.",
        "- *Relevance:* long reviews mix many aspects, which is why topic discovery runs at sentence "
        "level and why the annotation pool is capped at 120 words.", "",
        "## Frequent words and phrases", "",
        f"- Top unigrams: {', '.join(s['top_unigrams'][:10])}.",
        f"- Top bigrams: {', '.join(s['top_bigrams'][:10])}.",
        "- *Relevance:* first look at the real aspect vocabulary; the BERTopic topics are compared "
        "against these terms. Generic words (\"great\", \"good\") indicate sentiment, not aspects.", "",
        "## Review volume over time", "",
        f"- Months with at least {MIN_MONTHLY_REVIEWS} reviews: **{s['months_enough']} of {s['months_total']}**.",
        "- *Relevance (RQ5):* aspect-level monthly trends need enough reviews per month; thin months are "
        "pooled into quarters or flagged, because small samples produce swings that are noise.", "",
        "## Missing values (raw sample)", "",
        s["missing_markdown"], "",
        "- *Relevance:* the loader already drops reviews without text, rating or timestamp, so the table "
        "mainly documents data quality for the dataset section of the report.", "",
    ]
    if s.get("prefix_years"):
        lines += ["## Representativeness of the scanned prefix", "",
                  f"- Reviews per year in the scanned prefix: {s['prefix_years']}.",
                  "- *Relevance:* the file was read from its start. If these years are concentrated in a few "
                  "years, the sample is not representative of the category and this must be stated as a "
                  "limitation (or the time-windowed variant used).", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(check_prefix: bool = False) -> int:
    config.ensure_dirs()
    if not config.CLEAN_FILE.exists():
        log.error("%s not found. Run `python -m src.preprocessing` first.", config.CLEAN_FILE)
        return 1
    clean = pd.read_parquet(config.CLEAN_FILE)
    raw = pd.read_parquet(config.SAMPLE_RAW_FILE) if config.SAMPLE_RAW_FILE.exists() else clean
    uni, bi = top_ngrams(clean, 1), top_ngrams(clean, 2)
    vol = monthly_volume(clean)
    figs = make_figures(clean, uni, bi, vol)

    miss = missing_value_table(raw)
    uni.to_csv(config.EDA_DIR / "top_unigrams.csv", index=False)
    bi.to_csv(config.EDA_DIR / "top_bigrams.csv", index=False)
    vol.to_csv(config.EDA_DIR / "monthly_volume.csv", index=False)
    clean.groupby(["parent_asin", "year"]).size().unstack(fill_value=0).to_csv(
        config.EDA_DIR / "reviews_per_product_year.csv")
    miss.to_csv(config.EDA_DIR / "missing_values.csv")

    summary = {
        "n_reviews": int(len(clean)),
        "n_products": int(clean["parent_asin"].nunique()),
        "date_min": clean["timestamp"].min().date().isoformat(),
        "date_max": clean["timestamp"].max().date().isoformat(),
        "ratings": rating_summary(clean),
        "length": length_summary(clean),
        "top_unigrams": uni["ngram"].tolist(),
        "top_bigrams": bi["ngram"].tolist(),
        "months_total": int(len(vol)),
        "months_enough": int(vol["enough_for_trend"].sum()),
        "missing_markdown": miss.to_markdown() if _has_tabulate() else miss.to_string(),
    }
    if check_prefix:
        if config.PREFIX_CACHE_FILE.exists():
            summary["prefix_years"] = {int(k): int(v) for k, v in
                                       prefix_year_histogram(config.PREFIX_CACHE_FILE).items()}
        else:
            log.warning("Prefix cache %s not found; skipping prefix check", config.PREFIX_CACHE_FILE)
    write_report(summary, figs, config.EDA_DIR / "eda_report.md")
    (config.EDA_DIR / "eda_summary.json").write_text(
        json.dumps({k: v for k, v in summary.items() if k != "missing_markdown"}, indent=2, default=str),
        encoding="utf-8")
    log.info("EDA finished. Report: %s", config.EDA_DIR / "eda_report.md")
    return 0


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check-prefix", action="store_true",
                    help="stream the cached prefix and report its review-per-year spread")
    sys.exit(run(ap.parse_args().check_prefix))
