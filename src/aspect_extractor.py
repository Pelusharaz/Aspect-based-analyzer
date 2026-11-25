"""Phase 3: aspect extraction.

Finds the product aspects mentioned in each sentence and maps them to a
fixed aspect taxonomy for consumer electronics.

* Method A (``lexicon``)  spaCy noun chunks whose words match the seed
  lexicon of a category. Transparent, high precision, misses paraphrases.
* Method B (``hybrid``, primary)  Method A, plus noun chunks that match no
  seed word are embedded with a sentence-transformer and assigned to the
  nearest category prototype when the cosine similarity reaches
  ``EMBED_THRESHOLD``. Catches paraphrases ("juice lasts all day" -> battery).

Without spaCy's ``en_core_web_sm`` the noun chunks are replaced by a sliding
window of 1-2 word n-grams; without sentence-transformers Method B falls back
to Method A. The method actually used is logged and stored in the output.

Output: ``data/processed/aspect_mentions.parquet`` with one row per
(sentence, aspect category) and the matched span.

Usage::

    python -m src.aspect_extractor                 # hybrid (default)
    python -m src.aspect_extractor --method lexicon
"""
from __future__ import annotations

import argparse
import re
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

import config
from src.utils import get_logger, torch_device

log = get_logger("aspect_extractor", config.LOG_DIR / "aspect_extractor.log")

# --------------------------------------------------------------------------
# Taxonomy. Category names match docs/annotation_guide.md (lower-cased) so
# predictions and gold labels can be compared directly. Seed words are
# matched on lower-cased lemmas; multi-word seeds take precedence, so
# "sound quality" is SOUND, not BUILD_QUALITY. Revise the seeds after
# reading the topic tables, then freeze them before the final evaluation.
# --------------------------------------------------------------------------
TAXONOMY: dict[str, list[str]] = {
    "battery": ["battery life", "battery", "charge", "charging", "charger", "recharge", "mah",
                "drain", "power bank"],
    "sound": ["sound quality", "audio quality", "call quality", "noise cancellation", "sound",
              "audio", "bass", "treble", "volume", "noise", "mic", "microphone", "speaker"],
    "display": ["picture quality", "video quality", "image quality", "screen", "display",
                "resolution", "brightness", "picture", "color", "colour", "pixel", "hdr",
                "touchscreen"],
    "camera": ["camera", "lens", "photo", "zoom", "focus", "night vision", "footage"],
    "performance": ["performance", "speed", "fast", "slow", "lag", "processor", "memory",
                    "storage", "signal", "range", "streaming", "reception"],
    "connectivity": ["bluetooth", "wifi", "wi-fi", "connection", "pairing", "pair", "usb",
                     "port", "cable", "cord", "hdmi", "wireless", "network", "wi fi",
                     "internet", "connectivity"],
    "compatibility": ["compatibility", "compatible", "adapter", "iphone", "android", "mac",
                      "windows"],
    "build_quality": ["build quality", "build", "quality", "material", "plastic", "metal",
                      "design", "construction", "button", "case", "cover", "hinge", "finish",
                      "sturdy", "flimsy"],
    "durability": ["durability", "durable", "break", "die", "stopped working", "fall apart",
                   "longevity", "failure"],
    "comfort_fit": ["fit", "comfort", "comfortable", "ear", "size", "weight", "heavy", "strap",
                    "tips", "grip", "band"],
    "usability": ["setup", "set up", "installation", "install", "instructions", "manual",
                  "interface", "control", "software", "firmware", "update", "settings", "app",
                  "remote", "voice recognition", "voice command", "voice control"],
    "price_value": ["price", "value", "money", "cost", "deal", "worth", "cheap", "expensive",
                    "bargain", "budget", "discount", "sale", "dollar"],
    "customer_support": ["customer service", "customer support", "support", "warranty",
                         "return", "refund", "replacement", "seller", "company"],
    "shipping_packaging": ["shipping", "delivery", "package", "packaging", "box", "arrived",
                           "shipped", "arrive"],
}
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_THRESHOLD = 0.62

# Candidates that are never aspects although they look like one. Chosen by
# reading the most frequent false matches on the real data (2026-11-25):
# the products themselves and other devices ("device", "tablet", "router",
# "headphones", "alexa"), content rather than product features ("music",
# "videos", "channels"), and generic nouns ("job", "piece", "complaints").
# Phrases ("fitbit charge", "cable box") are product names that contain a seed.
NON_ASPECT_TERMS = frozenset(
    "device devices phone phones smartphone cellphone computer computers laptop laptops tablet "
    "tablets ipad ipod apple kindle echo dot fitbit firestick router routers modem headphone "
    "headphones earphones earbud earbuds headset alexa tv television tvs radio electronics hardware "
    "version model generation music song songs video videos movie movies show shows channel "
    "channels job piece pieces purchase order use complaint complaints description "
    "matter wall light friends friend eyes eye head feet foot shape wear plug customer customers buyer "
    "business market demand total traffic progress playing option system web website machine "
    "building view sight shot blue mail get buy keep stay live work "
    "kids kid gift present wife husband son daughter".split()
)
SKIP_PHRASES = frozenset({("fitbit", "charge"), ("charge", "hr"), ("cable", "box"),
                          ("smart", "plug"), ("fire", "stick"), ("echo", "dot"), ("fire", "tv")})

_GENERIC_HEADS = frozenset(
    "it this that thing things one product item unit everything something anything nothing "
    "time times day days lot lots way bit i you we they he she me my".split()
)
_WORD_RE = re.compile(r"[a-z][a-z\-']*")


def _build_lexicon() -> tuple[dict[str, str], dict[tuple[str, ...], str]]:
    single, multi = {}, {}
    for cat, words in TAXONOMY.items():
        for w in words:
            parts = tuple(w.split())
            if len(parts) == 1:
                single.setdefault(parts[0], cat)
            else:
                multi.setdefault(parts, cat)
    return single, multi


SINGLE_LEX, MULTI_LEX = _build_lexicon()


def is_non_aspect(words: list[str]) -> bool:
    """True for product names and nouns that are never aspects (see NON_ASPECT_TERMS)."""
    if any(tuple(words[i:i + 2]) in SKIP_PHRASES for i in range(len(words) - 1)):
        return True
    return bool(words) and words[-1] in NON_ASPECT_TERMS


def match_lexicon(words: list[str]) -> str | None:
    """Return the category of the first seed (multi-word first) in *words*."""
    if any(tuple(words[i:i + 2]) in SKIP_PHRASES for i in range(len(words) - 1)):
        words = [w for w in words if w not in {a for p in SKIP_PHRASES for a in p}]
    for n in (3, 2):
        for i in range(len(words) - n + 1):
            cat = MULTI_LEX.get(tuple(words[i:i + n]))
            if cat:
                return cat
    for w in reversed(words):  # the head of an English noun phrase is usually last
        cat = SINGLE_LEX.get(w)
        if cat:
            return cat
    return None


# --------------------------------------------------------------------------
# Candidate spans
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _get_parser():
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm", disable=["ner"])
        log.info("Using spaCy en_core_web_sm noun chunks")
        return nlp
    except Exception:
        log.warning("spaCy en_core_web_sm not available; using n-gram candidates. "
                    "Install it with `python -m spacy download en_core_web_sm`.")
        return None


def _ngram_candidates(sentence: str) -> list[tuple[str, list[str]]]:
    words = _WORD_RE.findall(sentence.lower())
    out, covered = [], set()
    for i in range(len(words) - 1):
        pair = words[i:i + 2]
        out.append((" ".join(pair), pair))
        if tuple(pair) in MULTI_LEX:  # "sound quality" must not also yield "quality"
            covered.update((i, i + 1))
    out += [(w, [w]) for i, w in enumerate(words) if i not in covered]
    return out


def candidate_spans(sentences: list[str], batch_size: int = 256) -> list[list[tuple[str, list[str]]]]:
    """For each sentence, a list of (span text, lemma list) candidates."""
    nlp = _get_parser()
    if nlp is None:
        return [_ngram_candidates(s) for s in sentences]
    result = []
    for doc in nlp.pipe(sentences, batch_size=batch_size):
        cands = []
        for chunk in doc.noun_chunks:
            toks = [t for t in chunk if not (t.is_stop or t.is_punct or t.like_num)]
            if not toks or chunk.root.lemma_.lower() in _GENERIC_HEADS:
                continue
            lemmas = [t.lemma_.lower() for t in toks]
            cands.append((" ".join(t.text for t in toks), lemmas))
        # verbs and adjectives that are themselves aspect seeds ("charges fast", "sounds great")
        for t in doc:
            if t.pos_ in ("VERB", "ADJ") and t.lemma_.lower() in SINGLE_LEX:
                cands.append((t.text, [t.lemma_.lower()]))
        result.append(cands)
    return result


# --------------------------------------------------------------------------
# Embedding fallback (Method B)
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_embedder():
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBED_MODEL, device=torch_device())
        log.info("Loaded %s for embedding-based aspect mapping", EMBED_MODEL)
        return model
    except Exception as exc:  # not installed or no network for the first download
        log.warning("sentence-transformers unavailable (%s); hybrid falls back to lexicon", exc)
        return None


def _prototypes(model) -> tuple[list[str], np.ndarray]:
    cats = list(TAXONOMY)
    protos = []
    for cat in cats:
        vecs = model.encode(TAXONOMY[cat], normalize_embeddings=True, show_progress_bar=False)
        p = vecs.mean(axis=0)
        protos.append(p / np.linalg.norm(p))
    return cats, np.vstack(protos)


def embed_assign(spans: list[str], threshold: float = EMBED_THRESHOLD) -> dict[str, str]:
    """Map each unique span to its nearest category if similarity >= threshold."""
    model = get_embedder()
    if model is None or not spans:
        return {}
    cats, protos = _prototypes(model)
    vecs = model.encode(spans, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    sims = vecs @ protos.T
    best = sims.argmax(axis=1)
    return {s: cats[b] for s, b, row in zip(spans, best, sims) if row[b] >= threshold}


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------
def extract_aspects(sentences: pd.DataFrame, method: str = "hybrid") -> pd.DataFrame:
    """Return one row per (sentence, aspect category) with the first matching span."""
    if method not in ("lexicon", "hybrid"):
        raise ValueError("method must be 'lexicon' or 'hybrid'")
    texts = sentences["sentence"].tolist()
    log.info("Extracting aspect candidates from %d sentences", len(texts))
    cands = candidate_spans(texts)

    unmatched: set[str] = set()
    lex_hits: list[list[tuple[str, str, str]]] = []
    for sent_cands in cands:
        hits = []
        for span, lemmas in sent_cands:
            cat = match_lexicon(lemmas)
            if cat:
                hits.append((cat, span, "lexicon"))
            elif len(span) > 2 and not is_non_aspect(lemmas):
                unmatched.add(span.lower())
        lex_hits.append(hits)

    emb_map: dict[str, str] = {}
    used = method
    if method == "hybrid":
        emb_map = embed_assign(sorted(unmatched))
        if get_embedder() is None:
            used = "lexicon (hybrid fallback)"
        log.info("Embedding mapped %d of %d unmatched candidate spans", len(emb_map), len(unmatched))

    rows = []
    meta = sentences[["review_id", "parent_asin", "rating", "timestamp", "sent_idx", "sentence"]]
    for rec, hits, sent_cands in zip(meta.itertuples(index=False), lex_hits, cands):
        seen: set[str] = set()
        all_hits = list(hits)
        if emb_map:
            all_hits += [(emb_map[s.lower()], s, "embedding") for s, _ in sent_cands
                         if s.lower() in emb_map]
        for cat, span, how in all_hits:
            if cat in seen:
                continue
            seen.add(cat)
            rows.append((*rec, cat, span, how))
    out = pd.DataFrame(rows, columns=["review_id", "parent_asin", "rating", "timestamp", "sent_idx",
                                      "sentence", "aspect_category", "aspect_span", "match"])
    out.attrs["method"] = used
    log.info("Found %d aspect mentions in %d sentences (method: %s)",
             len(out), out[["review_id", "sent_idx"]].drop_duplicates().shape[0] if len(out) else 0, used)
    return out


def extract_from_text(text: str, method: str = "hybrid") -> pd.DataFrame:
    """Aspect mentions for one free-text review (used by the dashboard)."""
    from src.preprocessing import clean_text_light, split_sentences

    sents = split_sentences(clean_text_light(text))
    frame = pd.DataFrame({"review_id": "input", "parent_asin": "", "rating": np.nan,
                          "timestamp": pd.NaT, "sent_idx": range(len(sents)), "sentence": sents})
    return extract_aspects(frame, method) if len(frame) else frame


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--method", choices=["lexicon", "hybrid"], default="hybrid")
    args = ap.parse_args(argv)
    config.ensure_dirs()
    if not config.SENTENCES_FILE.exists():
        log.error("%s not found. Run `python -m src.preprocessing` first.", config.SENTENCES_FILE)
        return 1
    sentences = pd.read_parquet(config.SENTENCES_FILE)
    mentions = extract_aspects(sentences, args.method)
    mentions["method"] = mentions.attrs.get("method", args.method)
    mentions.to_parquet(config.ASPECTS_FILE, index=False)
    counts = mentions["aspect_category"].value_counts()
    counts.rename("mentions").to_csv(config.OUTPUTS_DIR / "aspect_counts.csv")
    log.info("Wrote %s\n%s", config.ASPECTS_FILE, counts.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(run())
