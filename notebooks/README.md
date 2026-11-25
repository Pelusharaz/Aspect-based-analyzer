# Notebooks

Thin notebooks that call the modules in `src/` so the logic stays testable.

- `01_data_exploration.ipynb`: scan and product selection (Phase 2)
- `02_preprocessing.ipynb`: cleaning, EDA, annotation pool (Phase 2)

Phases 3-5 run from the command line (`python -m src.pipeline`) and their results are browsed
in the dashboard (`streamlit run dashboard/app.py`), so no extra notebooks are needed. If you
want one for the report, call the same functions (`src.topic_model.run`,
`src.aspect_extractor.extract_aspects`, `src.sentiment_classifier.classify`,
`src.temporal_analysis.aggregate`, `src.evaluation.evaluate`) the way `02` does.
