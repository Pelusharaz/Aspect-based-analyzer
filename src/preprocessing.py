"""Text preprocessing for review data.

Design rule: clean lightly. Negations, intensifiers, contrast words
("but"), punctuation and casing all carry sentiment, so the pipeline keeps
two versions of each review:

* ``text_clean``  light cleaning only (HTML, URLs, whitespace). This is the
                  input for sentence splitting, BERTopic and transformers.
* ``text_norm``   lower-cased with contractions expanded, used only for
                  classical features, LDA and word-frequency analysis.

Stopword removal and lemmatisation are applied only when tokens are built
for LDA or frequency counts (``tokenise``); they never touch ``text_clean``.

Optional libraries (NLTK stopwords, spaCy, langdetect) are used when
installed and replaced by simple fallbacks otherwise, so the module also
works in a minimal environment. The fallback in use is logged.
"""
from __future__ import annotations

import html
import json
import re
import sys
from functools import lru_cache
from typing import Iterable

import pandas as pd

import config
from src.utils import get_logger

log = get_logger("preprocessing", config.LOG_DIR / "preprocessing.log")

# --------------------------------------------------------------------------
# Light cleaning
# --------------------------------------------------------------------------
_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_WS_RE = re.compile(r"\s+")


def strip_html(text: str) -> str:
    """Replace line breaks with spaces, drop tags, decode entities."""
    text = _BR_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    return html.unescape(text)


def clean_text_light(text: str) -> str:
    """HTML, URLs, control characters and whitespace only.

    Casing, punctuation, emoji and contractions are kept on purpose.
    """
    if not isinstance(text, str):
        return ""
    text = strip_html(text)
    text = _URL_RE.sub(" ", text)
    text = _CTRL_RE.sub(" ", text)
    text = text.replace("’", "'").replace("‘", "'")
    return _WS_RE.sub(" ", text).strip()


_SPECIAL_CONTRACTIONS = {
    "can't": "cannot", "cant": "cannot", "won't": "will not", "shan't": "shall not",
    "ain't": "is not", "let's": "let us", "y'all": "you all",
}
_SUFFIX_RULES = [
    (re.compile(r"(\w+)n't\b"), r"\1 not"),
    (re.compile(r"(\w+)'re\b"), r"\1 are"),
    (re.compile(r"(\w+)'ve\b"), r"\1 have"),
    (re.compile(r"(\w+)'ll\b"), r"\1 will"),
    (re.compile(r"(\w+)'m\b"), r"\1 am"),
    (re.compile(r"(\w+)'d\b"), r"\1 would"),  # ambiguous (had/would); "would" is the more common reading
]
_SPECIAL_RE = re.compile("|".join(re.escape(k) for k in _SPECIAL_CONTRACTIONS), re.IGNORECASE)


def expand_contractions(text: str) -> str:
    """Expand contractions so negations become explicit tokens.

    "doesn't work" -> "does not work". Possessive/"is" ``'s`` is left alone
    because it cannot be resolved without parsing.
    """
    text = _SPECIAL_RE.sub(lambda m: _SPECIAL_CONTRACTIONS[m.group(0).lower()], text)
    for pattern, repl in _SUFFIX_RULES:
        text = pattern.sub(repl, text)
    return text


def normalise_for_classical(text_clean: str) -> str:
    """Lower-case and expand contractions (used for LDA / frequency counts)."""
    return expand_contractions(text_clean.lower())


# --------------------------------------------------------------------------
# Tokens, stopwords, lemmas
# --------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+")

# Words that stay even when stopwords are removed: they change polarity or
# signal contrast and intensity.
KEEP_WORDS = frozenset(config.NEGATION_WORDS | {
    "but", "very", "too", "only", "more", "most", "less", "few", "however", "although",
})

_BASIC_STOPWORDS = frozenset(
    "a an the and or if of to in on for with at by from up down out off over under again "
    "is are was were be been being am do does did doing have has had having i me my we our "
    "you your he him his she her it its they them their this that these those there here "
    "what which who whom when where why how all any both each other some such own same so "
    "than then once s t just also into about against between through during before after "
    "above below further while as until because will would could should can".split()
)


@lru_cache(maxsize=1)
def get_stopwords() -> frozenset[str]:
    """NLTK English stopwords if available, else a built-in list; negations removed."""
    try:
        from nltk.corpus import stopwords

        base = frozenset(stopwords.words("english"))
        log.info("Using NLTK stopword list (%d words)", len(base))
    except Exception:  # ImportError or LookupError (corpus not downloaded)
        base = _BASIC_STOPWORDS
        log.info("NLTK stopwords unavailable; using built-in list (%d words)", len(base))
    return frozenset(w for w in base if w not in KEEP_WORDS)


@lru_cache(maxsize=1)
def _get_spacy_lemmatiser():
    """Return a spaCy pipeline for lemmas, or None if no model is installed."""
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        log.info("Using spaCy en_core_web_sm for lemmatisation")
        return nlp
    except Exception:
        log.info("spaCy model en_core_web_sm not available; lemmatisation skipped")
        return None


def tokenise(text_norm: str, remove_stopwords: bool = True, lemmatise: bool = False) -> list[str]:
    """Tokenise a normalised review for LDA or frequency counts."""
    tokens = _TOKEN_RE.findall(text_norm)
    if remove_stopwords:
        stop = get_stopwords()
        tokens = [t for t in tokens if t not in stop]
    if lemmatise:
        nlp = _get_spacy_lemmatiser()
        if nlp is not None and tokens:
            from spacy.tokens import Doc

            doc = nlp(Doc(nlp.vocab, words=tokens))  # keeps our token boundaries
            tokens = [t if t in KEEP_WORDS else tok.lemma_.lower()
                      for t, tok in zip(tokens, doc)]
    return [t for t in tokens if not t.isdigit() and len(t) > 1]


# --------------------------------------------------------------------------
# Language filter
# --------------------------------------------------------------------------
_EN_FUNCTION_WORDS = frozenset(
    "the and is it to of a in for this that with was but not are have they you my on as "
    "be so very good great works work well one use bought".split()
)


@lru_cache(maxsize=1)
def _langdetect_available() -> bool:
    try:
        from langdetect import DetectorFactory

        DetectorFactory.seed = config.RANDOM_SEED
        return True
    except ImportError:
        log.info("langdetect not installed; using a function-word heuristic for English detection")
        return False


def is_english(text: str) -> bool:
    """True if *text* looks English.

    Uses langdetect when installed. The fallback counts common English
    function words and is deliberately lenient; it is meant to remove clearly
    foreign-language reviews, not to be a precise detector. Very short texts
    are accepted because neither method is reliable on them.
    """
    words = _TOKEN_RE.findall(text.lower())
    if len(words) < 5:
        return True
    if _langdetect_available():
        from langdetect import detect

        try:
            return detect(text) == "en"
        except Exception:
            return True
    share = sum(w in _EN_FUNCTION_WORDS for w in words) / len(words)
    return share >= 0.08


# --------------------------------------------------------------------------
# Sentences
# --------------------------------------------------------------------------
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@lru_cache(maxsize=1)
def _get_sentenciser():
    try:
        import spacy

        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        log.info("Using spaCy rule-based sentencizer")
        return nlp
    except ImportError:
        log.info("spaCy not installed; using regex sentence splitter")
        return None


def split_sentences(text: str) -> list[str]:
    """Split a cleaned review into sentences (spaCy sentencizer or regex)."""
    nlp = _get_sentenciser()
    if nlp is not None:
        parts = [s.text.strip() for s in nlp(text).sents]
    else:
        parts = [s.strip() for s in _SENT_SPLIT_RE.split(text)]
    return [s for s in parts if len(s) >= 3]


def explode_sentences(df: pd.DataFrame, text_col: str = "text_clean") -> pd.DataFrame:
    """One row per sentence, keeping the review id and metadata needed later."""
    rows = []
    for rec in df[["review_id", "parent_asin", "rating", "timestamp", text_col]].itertuples(index=False):
        for i, sent in enumerate(split_sentences(rec[4])):
            rows.append((rec[0], rec[1], rec[2], rec[3], i, sent))
    return pd.DataFrame(rows, columns=["review_id", "parent_asin", "rating", "timestamp",
                                       "sent_idx", "sentence"])


# --------------------------------------------------------------------------
# Whole-DataFrame cleaning with an audit trail
# --------------------------------------------------------------------------
def clean_dataframe(df: pd.DataFrame, min_chars: int = config.MIN_REVIEW_CHARS,
                    min_words: int = config.MIN_REVIEW_WORDS,
                    language: str | None = config.KEEP_LANGUAGE) -> tuple[pd.DataFrame, dict]:
    """Clean a raw review DataFrame and report how many rows each step removed."""
    report: dict = {"input_rows": int(len(df)), "steps": []}

    def record(step: str, before: int, after: int) -> None:
        report["steps"].append({"step": step, "removed": before - after, "remaining": after})
        log.info("%-32s removed %6d | remaining %6d", step, before - after, after)

    work = df.copy()

    n = len(work)
    work = work.dropna(subset=["text", "rating", "timestamp"])
    work = work[work["rating"].between(1, 5)]
    record("missing/invalid fields", n, len(work))

    work["text_clean"] = work["text"].map(clean_text_light)
    work["text_norm"] = work["text_clean"].map(normalise_for_classical)

    n = len(work)
    work = work[work["text_clean"].str.len() >= min_chars]
    work = work[work["text_norm"].str.count(_TOKEN_RE.pattern) >= min_words]
    record("too short", n, len(work))

    n = len(work)
    work = work.drop_duplicates(subset=["parent_asin", "text_norm"], keep="first")
    record("duplicate text within product", n, len(work))

    if language:
        n = len(work)
        if language != "en":
            raise ValueError("Only English filtering is implemented.")
        work = work[work["text_clean"].map(is_english)]
        record("non-English", n, len(work))

    work = work.reset_index(drop=True)
    work["n_chars"] = work["text_clean"].str.len()
    work["n_words"] = work["text_norm"].map(lambda t: len(_TOKEN_RE.findall(t)))
    work["year"] = work["timestamp"].dt.year
    work["year_month"] = work["timestamp"].dt.strftime("%Y-%m")
    report["output_rows"] = int(len(work))
    return work, report


def run(argv: Iterable[str] | None = None) -> int:
    """CLI: clean ``reviews_sample.parquet`` and write cleaned reviews and sentences."""
    config.ensure_dirs()
    if not config.SAMPLE_RAW_FILE.exists():
        log.error("%s not found. Run `python -m src.data_loader scan` and `extract` first.",
                  config.SAMPLE_RAW_FILE)
        return 1
    raw = pd.read_parquet(config.SAMPLE_RAW_FILE)
    clean, report = clean_dataframe(raw)
    clean.to_parquet(config.CLEAN_FILE, index=False)
    sentences = explode_sentences(clean)
    sentences.to_parquet(config.SENTENCES_FILE, index=False)
    report["n_sentences"] = int(len(sentences))
    config.CLEANING_REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Wrote %s (%d reviews) and %s (%d sentences)", config.CLEAN_FILE, len(clean),
             config.SENTENCES_FILE, len(sentences))
    return 0


if __name__ == "__main__":
    sys.exit(run())
