"""Phase 5: Streamlit dashboard.

Pages: Overview, Aspect Analysis, Temporal Analysis, Review Analyzer,
Model Evaluation. Everything except the Review Analyzer reads precomputed
files from ``data/processed`` and ``outputs``; nothing heavy runs at start-up.

Run from the project root:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

st.set_page_config(page_title="Aspect-Based Sentiment: Electronics Reviews", layout="wide")
COLORS = {"positive": "#4C78A8", "negative": "#E45756", "neutral": "#9D9D9D", "uncertain": "#E3B23C"}


@st.cache_data(show_spinner=False)
def load_parquet(path: str) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def missing(step: str) -> None:
    st.warning(f"No data yet. Run the pipeline first: `python -m src.pipeline` (missing step: {step}).")


reviews = load_parquet(str(config.CLEAN_FILE))
mentions = load_parquet(str(config.SENTIMENT_FILE))

st.sidebar.title("ABSA dashboard")
page = st.sidebar.radio("Page", ["Overview", "Aspect Analysis", "Temporal Analysis", "Review Analyzer",
                                 "Model Evaluation"])
products = sorted(reviews["parent_asin"].unique()) if reviews is not None else []
chosen = st.sidebar.multiselect("Products (parent_asin)", products, default=[])
exclude_uncertain = mentions is not None and st.sidebar.checkbox("Hide 'uncertain' labels", value=True)


def filtered_mentions() -> pd.DataFrame:
    m = mentions
    if chosen:
        m = m[m["parent_asin"].isin(chosen)]
    if exclude_uncertain:
        m = m[m["label"] != "uncertain"]
    return m


# --------------------------------------------------------------------------
if page == "Overview":
    st.title("Aspect-based sentiment of consumer electronics reviews")
    if reviews is None:
        missing("preprocess")
        st.stop()
    r = reviews[reviews["parent_asin"].isin(chosen)] if chosen else reviews
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews", f"{len(r):,}")
    c2.metric("Products", r["parent_asin"].nunique())
    c3.metric("Mean rating", f"{r['rating'].mean():.2f}")
    c4.metric("Aspect mentions", f"{len(filtered_mentions()):,}" if mentions is not None else "-")
    st.caption(f"Reviews from {r['timestamp'].min():%Y-%m-%d} to {r['timestamp'].max():%Y-%m-%d}.")
    left, right = st.columns(2)
    counts = r["rating"].round().astype(int).value_counts().sort_index().rename_axis("stars").reset_index(name="reviews")
    left.plotly_chart(px.bar(counts, x="stars", y="reviews", title="Rating distribution"), width="stretch")
    per_prod = r.groupby("parent_asin").agg(reviews=("review_id", "size"), mean_rating=("rating", "mean")).reset_index()
    right.plotly_chart(px.bar(per_prod.sort_values("reviews"), x="reviews", y="parent_asin", orientation="h",
                              color="mean_rating", title="Reviews per product"), width="stretch")
    report = config.EDA_DIR / "eda_report.md"
    if report.exists():
        with st.expander("EDA report"):
            st.markdown(report.read_text(encoding="utf-8").split("![")[0])

# --------------------------------------------------------------------------
elif page == "Aspect Analysis":
    st.title("Aspect analysis")
    if mentions is None:
        missing("sentiment")
        st.stop()
    m = filtered_mentions()
    agg = m.groupby(["aspect_category", "label"]).size().reset_index(name="mentions")
    order = m["aspect_category"].value_counts().index.tolist()
    st.plotly_chart(px.bar(agg, y="aspect_category", x="mentions", color="label", orientation="h",
                           category_orders={"aspect_category": order}, color_discrete_map=COLORS,
                           title="Mentions per aspect and sentiment"), width="stretch")
    net = (m.assign(s=m["label"].map({"positive": 1, "negative": -1, "neutral": 0}))
           .groupby("aspect_category")["s"].agg(["mean", "size"]).reset_index()
           .rename(columns={"mean": "net_sentiment", "size": "mentions"}))
    st.plotly_chart(px.scatter(net, x="mentions", y="net_sentiment", text="aspect_category", log_x=True,
                               title="Net sentiment (share positive - share negative) vs. volume"),
                    width="stretch")
    if not chosen and m["parent_asin"].nunique() > 1:
        heat = (m.assign(s=m["label"].map({"positive": 1, "negative": -1, "neutral": 0}))
                .pivot_table(index="parent_asin", columns="aspect_category", values="s", aggfunc="mean"))
        st.plotly_chart(px.imshow(heat, color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto",
                                  title="Net sentiment per product and aspect"), width="stretch")
    aspect = st.selectbox("Example sentences for aspect", order)
    label = st.radio("Sentiment", ["negative", "positive", "neutral"], horizontal=True)
    ex = m[(m["aspect_category"] == aspect) & (m["label"] == label)]
    st.dataframe(ex[["sentence", "aspect_span", "label_source", "tf_conf", "rating"]].head(25),
                 width="stretch", hide_index=True)

# --------------------------------------------------------------------------
elif page == "Temporal Analysis":
    st.title("Aspect sentiment over time")
    freq = st.radio("Bucket", ["Q", "M", "Y"], horizontal=True,
                    format_func={"Q": "Quarter", "M": "Month", "Y": "Year"}.get)
    if mentions is None:
        missing("sentiment")
        st.stop()
    from src.temporal_analysis import aggregate, trend_tests

    table = aggregate(filtered_mentions(), freq)
    aspects = st.multiselect("Aspects", sorted(table["aspect_category"].unique()),
                             default=list(table.groupby("aspect_category")["n"].sum().nlargest(4).index))
    t = table[table["aspect_category"].isin(aspects)]
    rel = t[t["reliable"]]
    st.caption(f"Periods with fewer than {config.MIN_BUCKET_MENTIONS} mentions are hidden "
               f"({int((~t['reliable']).sum())} hidden). Shaded bands: 95% Wilson intervals.")
    fig = px.line(rel, x="period", y="share_neg", color="aspect_category", markers=True,
                  title="Share of negative mentions")
    for aspect in aspects:
        g = rel[rel["aspect_category"] == aspect]
        fig.add_scatter(x=list(g["period"]) + list(g["period"][::-1]),
                        y=list(g["neg_ci_high"]) + list(g["neg_ci_low"][::-1]),
                        fill="toself", opacity=0.15, line={"width": 0}, showlegend=False, hoverinfo="skip")
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(px.line(rel, x="period", y="net_sentiment", color="aspect_category", markers=True,
                            title="Net sentiment"), width="stretch")
    st.subheader("Trend tests (Kendall tau on reliable periods)")
    st.dataframe(trend_tests(t), width="stretch", hide_index=True)
    st.caption("Associations with time only; they do not identify causes.")

# --------------------------------------------------------------------------
elif page == "Review Analyzer":
    st.title("Review analyzer")
    text = st.text_area("Paste a review", "The battery lasts all day and the sound is great, "
                        "but the Bluetooth connection keeps dropping and support never replied.", height=140)
    use_tf = st.checkbox("Use the transformer (slower on CPU, first run downloads the model)", value=True)
    if st.button("Analyse") and text.strip():
        from src.sentiment_classifier import analyse_text

        with st.spinner("Analysing..."):
            res = analyse_text(text, use_transformer=use_tf)
        if res.empty:
            st.info("No aspect from the taxonomy was found in this text.")
        else:
            show = res[["sentence", "aspect_category", "aspect_span", "label", "tf_conf", "vader_score",
                        "label_source"]]
            st.dataframe(show.style.map(lambda v: f"color: {COLORS.get(v, 'inherit')}", subset=["label"]),
                         width="stretch", hide_index=True)

# --------------------------------------------------------------------------
elif page == "Model Evaluation":
    st.title("Model evaluation")
    m = load_json(config.EVAL_DIR / "metrics.json")
    if m is None:
        missing("evaluate")
        st.stop()
    if m.get("gold"):
        g = m["gold"]
        st.subheader(f"Gold evaluation ({g['n_reviews']} annotated reviews)")
        ad = g["aspect_detection"]["micro"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Aspect precision", ad["precision"])
        c2.metric("Aspect recall", ad["recall"])
        c3.metric("Aspect F1", ad["f1"])
        rows = []
        for split in ("dev", "test"):
            for model, res in g.get(split, {}).items():
                if isinstance(res, dict) and res.get("n"):
                    rows.append({"split": split, "model": model, "n": res["n"], "accuracy": res["accuracy"],
                                 "macro_f1": res["macro_f1"], "weighted_f1": res["weighted_f1"]})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if "agreement" in g:
            st.write("Inter-annotator agreement:", g["agreement"])
    else:
        st.info("No gold annotations yet, so no accuracy can be reported. Annotate "
                "`data/annotated/annotation_pool.csv` into `data/annotated/annotations.csv` "
                "(see docs/annotation_guide.md) and re-run `python -m src.pipeline --only evaluate`.")
    if m.get("silver"):
        sv = m["silver"]
        st.subheader("Silver evaluation (LLM-drafted labels, not accuracy)")
        st.warning("These labels were drafted by an LLM and are not human-confirmed. The numbers show "
                   "agreement with another model and must not be reported as accuracy.")
        st.json({k: sv[k] for k in ("n_reviews", "aspect_detection", "dev", "test", "agreement") if k in sv},
                expanded=False)
    st.subheader("Proxy checks (plausibility, not accuracy)")
    st.json(m["proxy_checks"])
    tm = load_json(config.TOPICS_DIR / "topic_metrics.json")
    if tm:
        st.subheader("Topic models")
        st.json(tm)
        for name in ("bertopic", "lda"):
            tbl = load_csv(str(config.TOPICS_DIR / f"{name}_topics.csv"))
            if tbl is not None:
                with st.expander(f"{name} topics"):
                    st.dataframe(tbl, width="stretch", hide_index=True)
