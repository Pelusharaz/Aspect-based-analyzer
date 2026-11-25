"""Phase 4: aspect-level sentiment over time (RQ5).

For each aspect category and time bucket (quarter by default) the module
computes the number of mentions, the share of positive and negative
mentions with 95% Wilson intervals, and the net sentiment
(share positive - share negative). Buckets with fewer than
``MIN_BUCKET_MENTIONS`` mentions are kept in the table but flagged and left
out of trend tests and plots, because small buckets swing by chance.

Trend test: Kendall's tau between bucket order and net sentiment over the
reliable buckets (a monotonic-trend test in the spirit of Mann-Kendall).
These are descriptive associations with time; they do not identify causes.
"uncertain" labels are excluded from the shares.

Usage::

    python -m src.temporal_analysis              # quarterly
    python -m src.temporal_analysis --freq M     # monthly
"""
from __future__ import annotations

import argparse
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src.utils import get_logger  # noqa: E402

log = get_logger("temporal", config.LOG_DIR / "temporal.log")


def wilson_interval(k, n, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """95% Wilson score interval for k successes out of n (vectorised)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n > 0, k / n, np.nan)
        denom = 1 + z ** 2 / n
        centre = (p + z ** 2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def aggregate(mentions: pd.DataFrame, freq: str = "Q", min_n: int = config.MIN_BUCKET_MENTIONS
              ) -> pd.DataFrame:
    """Per aspect x period counts, shares, Wilson intervals and a reliability flag."""
    work = mentions[mentions["label"].isin(["positive", "negative", "neutral"])].copy()
    ts = pd.to_datetime(work["timestamp"], utc=True).dt.tz_localize(None)
    work["period"] = ts.dt.to_period(freq).astype(str)
    grp = work.groupby(["aspect_category", "period"])["label"]
    table = grp.value_counts().unstack(fill_value=0)
    for col in ("positive", "negative", "neutral"):
        if col not in table:
            table[col] = 0
    table = table[["positive", "negative", "neutral"]].reset_index()
    table["n"] = table[["positive", "negative", "neutral"]].sum(axis=1)
    table["share_pos"] = table["positive"] / table["n"]
    table["share_neg"] = table["negative"] / table["n"]
    table["pos_ci_low"], table["pos_ci_high"] = wilson_interval(table["positive"], table["n"])
    table["neg_ci_low"], table["neg_ci_high"] = wilson_interval(table["negative"], table["n"])
    table["net_sentiment"] = table["share_pos"] - table["share_neg"]
    table["reliable"] = table["n"] >= min_n
    return table.sort_values(["aspect_category", "period"]).reset_index(drop=True)


def trend_tests(table: pd.DataFrame, min_buckets: int = 4) -> pd.DataFrame:
    from scipy.stats import kendalltau

    rows = []
    for aspect, grp in table[table["reliable"]].groupby("aspect_category"):
        if len(grp) < min_buckets:
            rows.append({"aspect_category": aspect, "n_buckets": len(grp), "kendall_tau": np.nan,
                         "p_value": np.nan, "direction": "too few reliable periods"})
            continue
        tau, p = kendalltau(np.arange(len(grp)), grp["net_sentiment"].to_numpy())
        direction = ("no significant trend" if not (p < 0.05)
                     else "improving" if tau > 0 else "declining")
        rows.append({"aspect_category": aspect, "n_buckets": len(grp), "kendall_tau": round(float(tau), 3),
                     "p_value": round(float(p), 4), "direction": direction,
                     "first_period": grp["period"].iloc[0], "last_period": grp["period"].iloc[-1]})
    return pd.DataFrame(rows)


def plot_aspects(table: pd.DataFrame, top_k: int = 6) -> str | None:
    rel = table[table["reliable"]]
    if rel.empty:
        return None
    aspects = rel.groupby("aspect_category")["n"].sum().sort_values(ascending=False).head(top_k).index
    fig, axes = plt.subplots(len(aspects), 1, figsize=(9, 2.2 * len(aspects)), sharex=True, squeeze=False)
    periods = sorted(rel["period"].unique())
    xpos = {p: i for i, p in enumerate(periods)}
    for ax, aspect in zip(axes[:, 0], aspects):
        g = rel[rel["aspect_category"] == aspect]
        x = g["period"].map(xpos)
        ax.plot(x, g["share_pos"], color="#4C78A8", label="positive")
        ax.fill_between(x, g["pos_ci_low"], g["pos_ci_high"], color="#4C78A8", alpha=0.2)
        ax.plot(x, g["share_neg"], color="#E45756", label="negative")
        ax.fill_between(x, g["neg_ci_low"], g["neg_ci_high"], color="#E45756", alpha=0.2)
        ax.set_ylim(0, 1)
        ax.set_ylabel(aspect.replace("_", " "), fontsize=8)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    step = max(1, len(periods) // 12)
    axes[-1, 0].set_xticks(range(0, len(periods), step))
    axes[-1, 0].set_xticklabels(periods[::step], rotation=45, fontsize=8)
    fig.suptitle("Share of positive / negative mentions per period (95% Wilson CI, reliable periods only)",
                 fontsize=9)
    fig.tight_layout()
    out = config.FIGURES_DIR / "temporal" / "aspect_trends.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out.relative_to(config.PROJECT_ROOT).as_posix()  # relative: portable across machines


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--freq", default="Q", choices=["M", "Q", "Y"], help="bucket size")
    args = ap.parse_args(argv)
    config.ensure_dirs()
    if not config.SENTIMENT_FILE.exists():
        log.error("%s not found. Run `python -m src.sentiment_classifier` first.", config.SENTIMENT_FILE)
        return 1
    mentions = pd.read_parquet(config.SENTIMENT_FILE)
    table = aggregate(mentions, args.freq)
    trends = trend_tests(table)
    table.to_csv(config.TEMPORAL_DIR / f"aspect_sentiment_by_period_{args.freq}.csv", index=False)
    trends.to_csv(config.TEMPORAL_DIR / f"trend_tests_{args.freq}.csv", index=False)
    fig = plot_aspects(table)
    summary = {"freq": args.freq, "min_bucket_mentions": config.MIN_BUCKET_MENTIONS,
               "n_buckets": int(len(table)), "n_reliable": int(table["reliable"].sum()), "figure": fig}
    (config.TEMPORAL_DIR / "temporal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Temporal analysis: %d buckets (%d reliable)\n%s", len(table), table["reliable"].sum(),
             trends.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(run())
