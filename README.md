# Aspect-Based Sentiment Analysis of Consumer Electronics Reviews

MSc Computer Science, Text Web Mining. The pipeline discovers the aspects customers discuss in
Amazon Electronics reviews, classifies sentiment per aspect, and tracks aspect-level opinion
over time. The evaluation design uses a 400-review hand-annotated sample; those labels are
currently LLM drafts that a human still has to confirm.

**Working title:** *Aspect-Based Sentiment Analysis of Consumer Electronics Reviews: Combining
Unsupervised Aspect Discovery with Transformer-Based Aspect-Level Polarity Classification and
Temporal Analysis.*

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Research plan, dataset choice | Done (Claude Doc "Phase 1: Aspect-Based Sentiment Analysis Project Plan") |
| 2 | Data acquisition, cleaning, EDA, annotation sample | **Run on the real data** (2026-11-25) |
| 3 | LDA/BERTopic, aspect extraction, aspect sentiment | **Implemented and run** (CPU) |
| 4 | Evaluation and temporal analysis | **Implemented and run**; silver evaluation done, gold evaluation waits for human-confirmed labels |
| 5 | Streamlit dashboard | **Implemented** (`streamlit run dashboard/app.py`) |
| 6 | Report, diagrams, presentation | Slides and project summary done (`notes_presentations/`); written report not started |

### Annotation status (2026-12-01)

| Labels | State |
|---|---|
| `annotations.csv` (primary, gold) | **Missing**: needs a human |
| `annotations_second_annotator.csv` | All 100 overlap reviews, 203 rows; its commit calls it "AI-assisted", so who labelled it must be confirmed |
| `annotations_llm_draft.csv` | All 400 reviews, 728 rows, drafted by Claude; git-ignored, so back it up |
| BERTopic topic labels | All 47 drafted by Claude (`label_source` = `llm_draft`); 28 match an aspect category |

**No model-quality number exists until a human confirms the labels.** Scores against the LLM
draft are reported separately as "silver" and only show agreement with another model.

## Compute plan

Everything runs on a 4-thread laptop CPU (no GPU), with caps that keep each step in minutes.
Measured on 2026-11-25:

| Step | Time | Note |
|---|---|---|
| scan (3M lines, 465 MB) | 56 min | download speed bound; done once, then cached |
| extract, preprocess, EDA, sample | 7 min | |
| topics (LDA + BERTopic on 30k sentences) | ~12 min | `ABSA_TOPIC_MAX_SENTENCES` |
| aspects (121k sentences) | 6-10 min | spaCy parse + MiniLM embeddings |
| sentiment | 8 min | transformer on `ABSA_MAX_TRANSFORMER` (3,000) mentions; VADER on all |
| temporal, evaluate | < 1 min | |

Colab (below) is optional: with a GPU the transformer can label every mention instead of a
sample. The code uses the GPU automatically when one is present.

## Setup (Windows PowerShell, from the project folder)

```powershell
py -m venv .venv        # use the Windows launcher, not an MSYS2/Git-Bash python
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-ml.txt             # Phases 3-5 (torch CPU, transformers, BERTopic, Streamlit)
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('stopwords')"
python -m pytest -q                            # all tests should pass
pip freeze > requirements.lock.txt             # record the exact environment
```

## Running everything

```powershell
python -m src.pipeline --list          # which steps are done / to do
python -m src.pipeline                 # run every step that has no output yet
python -m src.pipeline --from aspects  # re-run a step and everything after it
python -m src.pipeline --only evaluate # one step (e.g. after adding annotations)
streamlit run dashboard/app.py         # dashboard at http://localhost:8501
```

Steps, in order: `scan, extract, preprocess, eda, sample, topics, aspects, sentiment, temporal,
evaluate`. A failed step stops the run with its error; fix it and run again, finished steps are
skipped. The annotation pool is never re-drawn automatically. Each step can also be run on its
own (`python -m src.<module>`), as listed below.

### On Google Colab (GPU)

All paths in `config.py` are relative to the project folder, so the simplest set-up is to keep
the whole project folder on Google Drive; `data/`, `models/` and `outputs/` then survive
disconnects automatically. `ABSA_*` variables override settings (sample sizes, caps), not paths.

1. Zip the project on your laptop, without `.venv` and `data/raw`. Do this while no pipeline
   step is running (Windows cannot read a file another process is writing). Code only:
   `Compress-Archive -Force -Path config.py,README.md,requirements.txt,requirements-ml.txt,src,dashboard,docs,tests,notebooks -DestinationPath absa.zip`
   To carry finished local results along, add `,data\processed,data\annotated,outputs,models` to `-Path`.
2. Upload `absa.zip` to `My Drive` in Google Drive.
3. In Colab: New notebook > Runtime > Change runtime type > **T4 GPU**.
4. Run these cells:

```python
from google.colab import drive
drive.mount('/content/drive')
```
```python
!cd /content/drive/MyDrive && unzip -oq absa.zip -d Aspect-based-analyzer   # first time only
%cd /content/drive/MyDrive/Aspect-based-analyzer
!pip install -q -r requirements.txt -r requirements-ml.txt
!python -m spacy download en_core_web_sm -q
import torch; print("GPU:", torch.cuda.is_available())
```
```python
import os
os.environ["ABSA_MAX_TRANSFORMER"] = "300000"     # GPU: classify every aspect mention
os.environ["ABSA_TOPIC_MAX_SENTENCES"] = "100000" # GPU: larger topic-model sample
!python -m src.pipeline --list
!python -m src.pipeline                           # skips steps whose output already exists
```

To redo the model steps on the GPU after a CPU run: `!python -m src.pipeline --from topics`.
The code picks the GPU automatically when one is present. Download the results by zipping
`data/processed` and `outputs` from Drive, or just run the dashboard locally against the same
folder synced back to your laptop. Free sessions disconnect after inactivity; every step writes
its output before the next one starts, so re-running `python -m src.pipeline` resumes.

## Individual steps

Phase 2:

```powershell
python -m src.data_loader scan                 # stream ~3M review lines, cache them, rank products
# open outputs\eda\product_candidates.csv, decide which products to use
python -m src.data_loader extract              # automatic selection ...
python -m src.data_loader extract --asins B0XXXXXXX B0YYYYYYY   # ... or your own choice
python -m src.preprocessing                    # clean reviews, split sentences
python -m src.eda --check-prefix               # EDA report + prefix representativeness check
python -m src.sampling                         # draw the 400-review annotation pool
```

Outputs: `outputs/eda/eda_report.md` (each observation with its relevance to the research
questions), `outputs/figures/eda/*.png`, `data/processed/reviews_clean.parquet`,
`data/processed/sentences.parquet`, `data/processed/cleaning_report.json` (rows removed at each
step) and `data/processed/selected_products.json` (full sampling provenance).

Phases 3-5:

```powershell
python -m src.topic_model             # LDA + BERTopic -> outputs/topics/*_topics.csv, topic_metrics.json
python -m src.aspect_extractor        # -> data/processed/aspect_mentions.parquet
python -m src.sentiment_classifier    # -> data/processed/aspect_sentiment.parquet
python -m src.temporal_analysis       # -> outputs/temporal/*.csv, outputs/figures/temporal/
python -m src.evaluation              # -> outputs/evaluation/evaluation_report.md, metrics.json
```

Settings live in `config.py` and can be overridden with `ABSA_<NAME>` environment variables
(for example `ABSA_MAX_LINES_SCAN=1000000`).

## Results of the first full run (2026-11-25)

Descriptive outputs only; none of these is a model-accuracy figure.

- Data: 34,143 cleaned reviews of 10 products (2007-2023), 121,051 sentences.
- Topics (30k sentences): BERTopic 47 topics, mean NPMI 0.027, diversity 0.71; LDA 15 topics,
  NPMI -0.017, diversity 0.91. Tables with representative sentences: `outputs/topics/`.
- Aspects: 69,977 mentions in 53,957 sentences (98% lexicon, 2% embedding); most frequent are
  price/value, sound, usability and connectivity.
- Sentiment: transformer on 3,000 mentions, VADER on the rest. Proxy checks: VADER and the
  transformer agree on 56% of mentions; review-level predicted polarity agrees with the star
  rating (1-2 vs 4-5) for 83% of 16,475 reviews.
- Temporal (quarterly, >= 30 mentions per period): 382 reliable periods. Kendall trend tests
  show improving net sentiment for display (tau 0.67, p < 0.001) and build quality (tau 0.28,
  p = 0.018); the other aspects show no significant trend. Product mix changes over time, so
  these are associations, not causes.

## Silver evaluation (2026-12-01, not accuracy)

Scored against the LLM draft. The draft was written before Claude saw any pipeline
prediction, but 29 rows of the second-annotator file (13 reviews) and the star ratings of the
first few reviews had been seen. Details: `outputs/evaluation/evaluation_report.md`.

| Measure | Result |
|---|---|
| Aspect detection, hybrid (400 reviews) | P 0.631, R 0.572, F1 0.600 |
| Aspect detection, lexicon only | P 0.640, R 0.569, F1 0.603 |
| Polarity on TEST (213 pairs), DeBERTa | agreement 0.784, macro F1 0.557 |
| Polarity on TEST (213 pairs), VADER | agreement 0.587, macro F1 0.481 |
| DeBERTa above the 0.6 threshold (206 pairs) | agreement 0.796, macro F1 0.561 |
| LLM draft vs second-annotator file (100 reviews) | kappa 0.76 aspects, 0.85 polarity (not human agreement) |

The uncertainty threshold stays at its default of 0.6: it is only tuned on gold DEV labels.

## What is left for you

1. **Confirm the labels.** Read each review in `annotation_pool.csv` (at least 300 of 400),
   correct the rows in `annotations_llm_draft.csv`, and save the result as
   `data/annotated/annotations.csv`. Do not just rename the draft (`docs/annotation_guide.md`,
   rule 10). State the LLM pre-labelling in the methodology.
2. **Settle the second annotator.** Confirm who made `annotations_second_annotator.csv`. If it
   was not a person working alone, have the 100 overlap reviews labelled by one.
3. Run `python -m src.pipeline --only evaluate`, then `--only sentiment` (the uncertainty
   threshold is tuned on DEV), then `--only evaluate` again for the final TEST numbers.
4. Confirm the drafted topic labels in `outputs/topics/bertopic_topics.csv`.
5. Decide how to cover the SemEval transfer question (RQ3), or state that it was replaced.
6. Optional: re-run `--from topics` on Colab with `ABSA_MAX_TRANSFORMER=300000`. Re-running
   topics rewrites the topic table, so save the confirmed labels first.
7. Write the report.

## Annotation and agreement

Protocol and rules: `docs/annotation_guide.md`. Decision taken for this project: you annotate
the shuffled pool (target 400, minimum 300), a classmate annotates the 100 overlap items for
Cohen's kappa; if nobody is available you re-annotate those 100 after at least 7 days and
report it honestly as intra-annotator agreement. Annotated reviews are excluded from all
training and tuning (`src.sampling.exclude_annotated`); only the *dev* half may be used to
tune confidence thresholds, and the *test* half is touched once for final reporting.

## Project layout

```
config.py                  paths, seeds, sampling thresholds
src/data_loader.py         stream + cache + product selection (Phase 2)
src/preprocessing.py       light cleaning, two text versions, sentences (Phase 2)
src/eda.py                 EDA figures, tables, report (Phase 2)
src/sampling.py            stratified annotation pool, leakage control (Phase 2)
src/utils.py               logging, seeding, GPU detection
src/topic_model.py         LDA baseline + BERTopic, NPMI coherence, diversity (Phase 3)
src/aspect_extractor.py    taxonomy, lexicon + embedding aspect extraction (Phase 3)
src/sentiment_classifier.py VADER baseline + DeBERTa ABSA transformer, uncertainty (Phase 3)
src/temporal_analysis.py   per-period shares, Wilson CIs, Kendall trend tests (Phase 4)
src/evaluation.py          gold and silver metrics, threshold tuning on DEV, kappa, proxy checks (Phase 4)
src/pipeline.py            runs all steps in order, resumable
dashboard/app.py           Streamlit dashboard, 5 pages (Phase 5)
notebooks/                 thin notebooks that call src/
docs/                      annotation guide, dataset documentation
notes_presentations/       slides (short and full version) and the project summary (Word)
tests/                     pytest suite (synthetic data only)
```

## Known limitations of the current code

- The scan reads the file from its beginning. `--check-prefix` showed the 3M-line prefix spans
  1998-2023 with most reviews in 2014-2022, so it is not concentrated in a few years; it is
  still a prefix, not a random sample of the category.
- Automatic selection picked the 10 most-reviewed products, which include three Fire TV Stick
  versions and two Echo Dot versions. Use `extract --asins ...` for a more varied set.
- The transformer is a pretrained ABSA model (`yangheng/deberta-v3-base-absa-v1.1`), used as is;
  it was not fine-tuned on this data. On CPU it labels a sample of 3,000 mentions (all annotation-pool mentions included); VADER labels
  the rest (`label_source` column says which).
- The aspect taxonomy and its seed words were refined by reading the most frequent false
  matches on this data. Freeze them before the final evaluation and report that they were tuned
  on unlabelled data (never on the annotation pool).
- Reviews have no product names; the candidate report shows sample titles and frequent words
  instead.
- The data licence is not stated on the dataset page; cite the provider and use the data for
  academic research only.
- Unit tests use invented data. They prove the code behaves as designed, not that the real
  data looks as expected.

## Dataset citation

Y. Hou, J. Li, Z. He, A. Yan, X. Chen and J. McAuley, "Bridging Language and Items for
Retrieval and Recommendation," arXiv:2403.03952, 2024 (verify the reference on arXiv before
submission).
