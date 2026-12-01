# Annotation guide (one page)

Purpose: build the human-labelled evaluation set for aspect extraction and aspect-level
sentiment. These labels are the ground truth for the whole project, so consistency matters
more than speed.

## What you receive

`data/annotated/annotation_pool.csv`, shuffled, columns `annotation_order, review_id,
parent_asin, rating, timestamp, split, overlap, text`. Work **in `annotation_order`**.
Do not look at `rating` while labelling: star ratings are not aspect labels and seeing them
biases you. (The second annotator's file has no rating at all.)

## What you produce

A long-format CSV, one row per aspect mention, saved as
`data/annotated/annotations.csv` using `annotations_TEMPLATE.csv` (the second annotator saves
`data/annotated/annotations_second_annotator.csv`). `python -m src.evaluation` reads exactly
these two file names:

| column | content |
|---|---|
| review_id | copied from the pool |
| aspect_category | one value from the taxonomy below |
| aspect_span | the exact words in the review that mention the aspect (empty if implicit) |
| polarity | `positive`, `negative` or `neutral` |
| notes | optional: sarcasm, comparison, unsure, ... |

A review with no product aspect gets no rows. Keep a list of those `review_id`s too
(a row with `aspect_category = NONE` is fine) so recall is measurable.

## Taxonomy (draft)

`BATTERY, SOUND, DISPLAY, CAMERA, BUILD_QUALITY, PRICE_VALUE, PERFORMANCE, CONNECTIVITY,
USABILITY, DURABILITY, COMFORT_FIT, SHIPPING_PACKAGING, CUSTOMER_SUPPORT, COMPATIBILITY, OTHER`

Case does not matter (the evaluation lower-cases it). The same names are used by the extractor
in `src/aspect_extractor.py` (`TAXONOMY`); if you change the list here, change it there too.
OTHER is never predicted, so OTHER rows count against recall: use it sparingly.

This list is a starting point. After the BERTopic step (Phase 3) you will revise it from the
topics the data really produces, **then freeze it before annotating**. Do not change it
mid-annotation. If you must, re-check all earlier items.

## Rules

1. **Polarity is about the aspect, not the review.** "Great screen but awful battery" gives
   DISPLAY positive and BATTERY negative.
2. **Explicit aspects**: label the span. **Implicit aspects** ("it died after a week") get a
   row with an empty span and the category you infer (DURABILITY, negative), plus the note
   `implicit`.
3. **Neutral** = the aspect is mentioned with no opinion ("it has two USB ports"). Do not use
   neutral for "unsure": write `unsure` in notes and pick your best guess.
4. **Negation** flips polarity of the stated opinion ("not good" is negative).
5. **Mixed opinion about the same aspect** ("good sound but a bit tinny"): use the dominant
   opinion; if truly balanced, label `neutral` and note `mixed`.
6. **Comparisons** ("better than my old one"): label the aspect being praised or criticised in
   *this* product; note `comparison`.
7. **Sarcasm** ("great, it broke on day one"): label the real meaning and add `sarcasm`.
8. **Ambiguous reference** ("it is terrible" with no aspect): do not guess an aspect. No row.
9. One row per distinct aspect mention; the same category mentioned twice with the same
   polarity in one sentence is one row.
10. Never copy labels from a model or an LLM without reading the review yourself.

## Agreement (second annotator)

- Primary annotator labels the whole pool (target 400, minimum 300 if time is short; the pool
  is shuffled and split dev/test along its order, so stopping at 300 is still valid).
- A second annotator labels only the `overlap` items (about 100), using
  `annotation_overlap_second_annotator.csv` and this guide, working alone.
- Report Cohen's kappa for (a) aspect category on matched spans and (b) polarity on matched
  aspects, and say how matching was done.
- **If no second person is available**: re-annotate the same 100 overlap items yourself after
  at least 7 days, without looking at your first labels, and report the result clearly as
  *intra-annotator* agreement. It is weaker evidence than inter-annotator agreement; say so
  in the limitations.
- If an LLM is used to pre-label for speed, every label must still be read and confirmed by
  the human annotator, and the use must be stated in the methodology. LLM-versus-human
  agreement can be reported as an extra, but it is never a substitute for the human agreement
  above.

## LLM draft

`data/annotated/annotations_llm_draft.csv` holds labels for all 400 reviews drafted by an LLM
(every row has `llm_draft` in `notes`). It is a starting point for the primary annotator, not
gold. Read the review first, then correct the rows, and save the confirmed ones as
`annotations.csv`. The second annotator must not see it.
