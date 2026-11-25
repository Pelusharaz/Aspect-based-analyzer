"""Phase 3: topic discovery with LDA (baseline) and BERTopic (primary).

Topics are discovered at sentence level (whole reviews mix aspects) on a
seeded sample of ``TOPIC_MAX_SENTENCES`` sentences, excluding annotated
reviews. Topic modelling is a *discovery* tool: it shows which themes the
reviews contain and is used to check and extend the aspect taxonomy in
``src/aspect_extractor.py``. It is not the aspect extractor.

Metrics (computed here without gensim so they run on any Python):

* NPMI coherence of the top-10 words of each topic, from document
  co-occurrence in the same sentences (Roeder et al. style, range -1..1).
* Topic diversity: share of unique words among all topics' top-25 words.

Outputs in ``outputs/topics``: ``<method>_topics.csv`` (keywords, size,
representative sentences, an empty ``label`` column for your manual
labels), ``topic_metrics.json``.

Usage::

    python -m src.topic_model                 # both methods
    python -m src.topic_model --method lda
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd

import config
from src.preprocessing import get_stopwords, normalise_for_classical, tokenise
from src.sampling import exclude_annotated
from src.utils import get_logger, torch_device, set_seed

log = get_logger("topic_model", config.LOG_DIR / "topic_model.log")

TOP_N_COHERENCE = 10
TOP_N_DIVERSITY = 25
# Words that dominate every topic but name no aspect.
EXTRA_STOPWORDS = frozenset(
    "great good love like works work well product one get got would really use used nice "
    "bought buy amazon item thing things also much even still just best easy recommend".split()
)


def sample_sentences(sentences: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    pool = exclude_annotated(sentences)
    pool = pool[pool["sentence"].str.split().str.len() >= 4]
    return pool.sample(n=min(n, len(pool)), random_state=seed).reset_index(drop=True)


def _tokens(sentences: pd.Series) -> list[list[str]]:
    return [[t for t in tokenise(normalise_for_classical(s)) if t not in EXTRA_STOPWORDS]
            for s in sentences]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def npmi_coherence(topics: list[list[str]], docs: list[list[str]], top_n: int = TOP_N_COHERENCE
                   ) -> list[float]:
    """Mean pairwise NPMI of each topic's top words over document co-occurrence."""
    vocab = {w for t in topics for w in t[:top_n]}
    doc_sets = [set(d) & vocab for d in docs]
    n_docs = len(doc_sets)
    df: dict[str, int] = {w: 0 for w in vocab}
    co: dict[tuple[str, str], int] = {}
    for d in doc_sets:
        for w in d:
            df[w] += 1
        for a, b in combinations(sorted(d), 2):
            co[(a, b)] = co.get((a, b), 0) + 1
    scores = []
    eps = 1e-12
    for t in topics:
        words = t[:top_n]
        vals = []
        for a, b in combinations(words, 2):
            pa, pb = df.get(a, 0) / n_docs, df.get(b, 0) / n_docs
            pab = co.get(tuple(sorted((a, b))), 0) / n_docs
            if pab == 0 or pa == 0 or pb == 0:
                vals.append(-1.0)
                continue
            pmi = np.log(pab / (pa * pb))
            vals.append(float(pmi / (-np.log(pab) + eps)))
        scores.append(float(np.mean(vals)) if vals else float("nan"))
    return scores


def topic_diversity(topics: list[list[str]], top_n: int = TOP_N_DIVERSITY) -> float:
    words = [w for t in topics for w in t[:top_n]]
    return round(len(set(words)) / max(len(words), 1), 4)


# --------------------------------------------------------------------------
# LDA
# --------------------------------------------------------------------------
def run_lda(sample: pd.DataFrame, docs: list[list[str]], n_topics: int, seed: int
            ) -> tuple[pd.DataFrame, list[list[str]]]:
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer

    vec = CountVectorizer(analyzer=lambda d: d, min_df=5, max_df=0.5)
    X = vec.fit_transform(docs)
    lda = LatentDirichletAllocation(n_components=n_topics, learning_method="online",
                                    random_state=seed, n_jobs=1, max_iter=20)
    doc_topic = lda.fit_transform(X)
    terms = vec.get_feature_names_out()
    topics = [[terms[i] for i in comp.argsort()[::-1][:TOP_N_DIVERSITY]] for comp in lda.components_]
    assign = doc_topic.argmax(axis=1)
    rows = []
    for k, words in enumerate(topics):
        members = np.where(assign == k)[0]
        best = members[np.argsort(-doc_topic[members, k])[:3]] if len(members) else []
        rows.append({"topic": k, "size": int(len(members)), "keywords": ", ".join(words[:10]),
                     "representative_sentences": " || ".join(sample.loc[best, "sentence"].str[:160]),
                     "label": ""})
    return pd.DataFrame(rows), topics


# --------------------------------------------------------------------------
# BERTopic
# --------------------------------------------------------------------------
def run_bertopic(sample: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, list[list[str]]] | None:
    try:
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer
        from sklearn.feature_extraction.text import CountVectorizer
        from umap import UMAP
    except ImportError as exc:
        log.warning("BERTopic stack not installed (%s); skipping. pip install -r requirements-ml.txt", exc)
        return None
    try:
        from hdbscan import HDBSCAN
    except ImportError:
        from sklearn.cluster import HDBSCAN  # scikit-learn >= 1.3

    from src.aspect_extractor import EMBED_MODEL

    docs = sample["sentence"].tolist()
    log.info("Embedding %d sentences with %s (CPU)", len(docs), EMBED_MODEL)
    embedder = SentenceTransformer(EMBED_MODEL, device=torch_device())
    emb = embedder.encode(docs, batch_size=128, show_progress_bar=False)
    stop = sorted(set(get_stopwords()) | EXTRA_STOPWORDS)
    # about 0.5% of the sample per cluster: 30k sentences give 150, which yields a few
    # dozen readable topics (0.2% gave ~100 near-duplicate topics on the real data)
    hdb_kwargs = {"min_cluster_size": max(30, len(docs) // 200), "min_samples": 10}
    if HDBSCAN.__module__.startswith("hdbscan"):  # the standalone package supports prediction
        hdb_kwargs.update(metric="euclidean", cluster_selection_method="eom", prediction_data=True)
    model = BERTopic(
        embedding_model=embedder,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(**hdb_kwargs),
        vectorizer_model=CountVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=5),
        calculate_probabilities=False,
        verbose=False,
    )
    assign, _ = model.fit_transform(docs, emb)
    info = model.get_topic_info()
    rows, topics = [], []
    for _, r in info.iterrows():
        k = int(r["Topic"])
        words = [w for w, _ in (model.get_topic(k) or [])]
        rep = model.get_representative_docs(k) or []
        rows.append({"topic": k, "size": int(r["Count"]), "keywords": ", ".join(words[:10]),
                     "representative_sentences": " || ".join(s[:160] for s in rep[:3]),
                     "label": "outlier" if k == -1 else ""})
        if k != -1:
            topics.append(list(dict.fromkeys(t for w in words for t in w.split())))  # unigrams, no repeats
    model_dir = config.MODELS_DIR / "bertopic"
    try:
        model.save(str(model_dir), serialization="safetensors", save_ctfidf=True,
                   save_embedding_model=EMBED_MODEL)
    except Exception as exc:  # saving is a convenience, not required downstream
        log.warning("Could not save BERTopic model: %s", exc)
    log.info("BERTopic found %d topics; %d of %d sentences are outliers",
             len(topics), int((np.asarray(assign) == -1).sum()), len(docs))
    return pd.DataFrame(rows), topics


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--method", choices=["lda", "bertopic", "both"], default="both")
    ap.add_argument("--max-sentences", type=int, default=config.TOPIC_MAX_SENTENCES)
    args = ap.parse_args(argv)
    config.ensure_dirs()
    set_seed(config.RANDOM_SEED)
    if not config.SENTENCES_FILE.exists():
        log.error("%s not found. Run `python -m src.preprocessing` first.", config.SENTENCES_FILE)
        return 1
    sample = sample_sentences(pd.read_parquet(config.SENTENCES_FILE), args.max_sentences, config.RANDOM_SEED)
    docs = _tokens(sample["sentence"])
    metrics: dict = {"n_sentences": int(len(sample)), "seed": config.RANDOM_SEED}

    results = {}
    if args.method in ("lda", "both"):
        log.info("Fitting LDA with %d topics on %d sentences", config.N_TOPICS_LDA, len(sample))
        results["lda"] = run_lda(sample, docs, config.N_TOPICS_LDA, config.RANDOM_SEED)
    if args.method in ("bertopic", "both"):
        bt = run_bertopic(sample, config.RANDOM_SEED)
        if bt is not None:
            results["bertopic"] = bt

    for name, (table, topics) in results.items():
        coh = npmi_coherence(topics, docs)
        tbl = table.copy()
        if name == "bertopic":
            tbl["npmi"] = [np.nan] + coh if (tbl["topic"] == -1).any() else coh
        else:
            tbl["npmi"] = coh
        tbl["npmi"] = tbl["npmi"].round(4)
        tbl.to_csv(config.TOPICS_DIR / f"{name}_topics.csv", index=False)
        metrics[name] = {"n_topics": len(topics),
                         "mean_npmi": round(float(np.nanmean(coh)), 4) if coh else None,
                         "topic_diversity": topic_diversity(topics)}
        log.info("%s: %s", name, metrics[name])
    (config.TOPICS_DIR / "topic_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("Topic tables written to %s. Label each topic by hand (aspect / not an aspect).",
             config.TOPICS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(run())
