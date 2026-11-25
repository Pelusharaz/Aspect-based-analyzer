"""Run the whole pipeline in order, skipping steps whose output already exists.

Usage (from the project root, with the virtual environment active)::

    python -m src.pipeline                 # everything that is not done yet
    python -m src.pipeline --from aspects  # re-run from a given step onwards
    python -m src.pipeline --only eda      # one step
    python -m src.pipeline --list          # show steps and whether they are done

The annotation pool is never re-drawn automatically once it exists, because
re-drawing after annotation has started would invalidate the evaluation set.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Callable

import config
from src.utils import get_logger

log = get_logger("pipeline", config.LOG_DIR / "pipeline.log")


@dataclass
class Step:
    name: str
    description: str
    output: Callable[[], object]
    action: Callable[[], int]


def _steps() -> list[Step]:
    from src import (aspect_extractor, data_loader, eda, evaluation, preprocessing, sampling,
                     sentiment_classifier, temporal_analysis, topic_model)

    return [
        Step("scan", "stream the file prefix, rank candidate products",
             lambda: config.CANDIDATES_FILE, lambda: data_loader.main(["scan"])),
        Step("extract", "select products, write their reviews",
             lambda: config.SAMPLE_RAW_FILE, lambda: data_loader.main(["extract"])),
        Step("preprocess", "clean reviews, split sentences",
             lambda: config.SENTENCES_FILE, lambda: preprocessing.run()),
        Step("eda", "EDA figures and report",
             lambda: config.EDA_DIR / "eda_report.md", lambda: eda.run(check_prefix=True)),
        Step("sample", "draw the annotation pool (once)",
             lambda: config.ANNOTATION_POOL_FILE, lambda: sampling.run()),
        Step("topics", "LDA and BERTopic topic discovery",
             lambda: config.TOPICS_DIR / "topic_metrics.json", lambda: topic_model.run([])),
        Step("aspects", "aspect extraction",
             lambda: config.ASPECTS_FILE, lambda: aspect_extractor.run([])),
        Step("sentiment", "aspect-level sentiment",
             lambda: config.SENTIMENT_FILE, lambda: sentiment_classifier.run([])),
        Step("temporal", "aspect sentiment over time",
             lambda: config.TEMPORAL_DIR / "temporal_summary.json", lambda: temporal_analysis.run([])),
        Step("evaluate", "gold evaluation (if annotated) and proxy checks",
             lambda: config.EVAL_DIR / "metrics.json", lambda: evaluation.run()),
    ]


def main(argv: list[str] | None = None) -> int:
    steps = _steps()
    names = [s.name for s in steps]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="start", choices=names, help="re-run this step and all later ones")
    ap.add_argument("--only", choices=names, help="run just this step (even if done)")
    ap.add_argument("--list", action="store_true", help="list steps and their state")
    args = ap.parse_args(argv)
    config.ensure_dirs()

    if args.list:
        for s in steps:
            print(f"{'done' if s.output().exists() else 'todo':5} {s.name:11} {s.description}")
        return 0

    forced = set()
    if args.only:
        steps = [s for s in steps if s.name == args.only]
        forced = {args.only}
    elif args.start:
        forced = set(names[names.index(args.start):])

    for s in steps:
        out = s.output()
        if s.name == "sample" and out.exists():
            log.info("[skip] sample: %s exists and is never re-drawn automatically", out)
            continue
        if s.name not in forced and out.exists():
            log.info("[skip] %s: %s already exists", s.name, out)
            continue
        log.info("[run ] %s: %s", s.name, s.description)
        t0 = time.time()
        code = s.action()
        if code != 0:
            log.error("Step '%s' failed (exit %s). Fix the error above, then re-run; "
                      "finished steps are skipped.", s.name, code)
            return code
        log.info("[done] %s in %.1f min", s.name, (time.time() - t0) / 60)
    log.info("Pipeline complete. Dashboard: streamlit run dashboard/app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
