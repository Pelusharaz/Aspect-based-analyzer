# Evaluation report

## Gold evaluation

**Not available yet.** `data\annotated\annotations.csv` does not exist. Annotate the pool in `data/annotated/annotation_pool.csv` following `docs/annotation_guide.md`, save the result with the columns of `annotations_TEMPLATE.csv`, then re-run `python -m src.evaluation` and `python -m src.sentiment_classifier`.

No accuracy figure may be reported until then.

## Silver evaluation (LLM-drafted labels, not accuracy)

Labels: `data/annotated/annotations_llm_draft.csv`, drafted by an LLM and not yet confirmed by a human. The numbers show agreement with another model. Do not report them as accuracy. The uncertainty threshold is not tuned on them.

Labelled reviews: 400 (728 rows).

- Aspect detection, hybrid (micro): P 0.6312, R 0.572, F1 0.6001.
- Aspect detection, lexicon only (micro): P 0.6399, R 0.5692, F1 0.6025.
- Best uncertainty threshold on DEV: {'threshold': 0.4, 'objective': 0.6199, 'macro_f1_confident': 0.6199, 'coverage': 1.0}
- LLM draft vs second-annotator file (not human agreement): {'n_reviews': 100, 'aspect_presence_kappa': 0.7617, 'polarity_kappa': 0.8532, 'polarity_pairs': 155}

### DEV

- vader: n=197, accuracy 0.4518, macro F1 0.3967, weighted F1 0.5196
- transformer: n=197, accuracy 0.8122, macro F1 0.6199, weighted F1 0.844
- final_confident_only: n=191, accuracy 0.8272, macro F1 0.632, weighted F1 0.8579

### TEST

- vader: n=213, accuracy 0.5869, macro F1 0.481, weighted F1 0.6606
- transformer: n=213, accuracy 0.784, macro F1 0.5566, weighted F1 0.8211
- final_confident_only: n=206, accuracy 0.7961, macro F1 0.5608, weighted F1 0.8266

## Proxy checks (not accuracy)

These compare the pipeline with signals that are *not* aspect labels. They show plausibility only.

- VADER vs transformer label agreement: 0.5613 (n=3000).
- Review-level predicted polarity vs star rating (1-2 vs 4-5): 0.8307 (n=16475).
- Label distribution: {'positive': 30128, 'neutral': 26803, 'negative': 12856, 'uncertain': 190}.
- Label source: {'vader': 66977, 'transformer': 3000}.
