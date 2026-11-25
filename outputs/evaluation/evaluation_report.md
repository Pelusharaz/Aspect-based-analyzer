# Evaluation report

## Gold evaluation

**Not available yet.** `data\annotated\annotations.csv` does not exist. Annotate the pool in `data/annotated/annotation_pool.csv` following `docs/annotation_guide.md`, save the result with the columns of `annotations_TEMPLATE.csv`, then re-run `python -m src.evaluation` and `python -m src.sentiment_classifier`.

No accuracy figure may be reported until then.

## Proxy checks (not accuracy)

These compare the pipeline with signals that are *not* aspect labels. They show plausibility only.

- VADER vs transformer label agreement: 0.5613 (n=3000).
- Review-level predicted polarity vs star rating (1-2 vs 4-5): 0.8307 (n=16475).
- Label distribution: {'positive': 30128, 'neutral': 26803, 'negative': 12856, 'uncertain': 190}.
- Label source: {'vader': 66977, 'transformer': 3000}.
