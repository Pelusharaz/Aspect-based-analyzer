import pandas as pd
import pytest

from src import data_loader as dl
from src import eda, preprocessing as pp, sampling


@pytest.fixture()
def clean_frame(review_file, patched_config):
    dl.main(["scan", "--source", str(review_file)])
    dl.main(["extract", "--source", str(review_file)])
    assert pp.run() == 0
    return pd.read_parquet(patched_config.CLEAN_FILE)


def test_pool_size_split_and_overlap(clean_frame):
    pool = sampling.draw_annotation_pool(clean_frame, size=40, overlap=8, seed=1)
    assert len(pool) == 40
    assert pool.review_id.is_unique
    assert pool.overlap.sum() == 8
    assert (pool.split == "dev").sum() == 20 and (pool.split == "test").sum() == 20


def test_any_prefix_of_the_pool_is_balanced_between_dev_and_test(clean_frame):
    pool = sampling.draw_annotation_pool(clean_frame, size=40, overlap=8, seed=1)
    pool = pool.sort_values("annotation_order")
    first30 = pool.head(30).split.value_counts()
    assert abs(first30["dev"] - first30["test"]) <= 1


def test_pool_is_stratified_by_rating(clean_frame):
    pool = sampling.draw_annotation_pool(clean_frame, size=40, overlap=8, seed=1)
    per_star = pool.rating.round().astype(int).value_counts()
    assert per_star.max() - per_star.min() <= 1  # equal allocation per star


def test_pool_is_reproducible(clean_frame):
    a = sampling.draw_annotation_pool(clean_frame, 40, 8, seed=3)
    b = sampling.draw_annotation_pool(clean_frame, 40, 8, seed=3)
    assert list(a.review_id) == list(b.review_id)


def test_overlap_larger_than_pool_is_rejected(clean_frame):
    with pytest.raises(ValueError):
        sampling.draw_annotation_pool(clean_frame, size=10, overlap=20, seed=1)


def test_sampling_cli_writes_files_and_hides_ratings_from_second_annotator(clean_frame, patched_config):
    assert sampling.run() == 0
    second = pd.read_csv(patched_config.ANNOTATION_OVERLAP_FILE)
    assert list(second.columns) == ["review_id", "text"]  # no rating, no split
    assert len(second) == 10
    ids = set(patched_config.EXCLUDED_IDS_FILE.read_text().split())
    assert len(ids) == 50
    assert (patched_config.ANNOTATED_DIR / "annotations_TEMPLATE.csv").exists()


def test_sampling_refuses_to_redraw_after_annotation_started(clean_frame, patched_config):
    assert sampling.run() == 0
    assert sampling.run() == 1


def test_exclude_annotated_removes_pool_ids(clean_frame, patched_config):
    sampling.run()
    remaining = sampling.exclude_annotated(clean_frame)
    ids = set(patched_config.EXCLUDED_IDS_FILE.read_text().split())
    assert not set(remaining.review_id) & ids
    assert len(remaining) == len(clean_frame) - len(ids & set(clean_frame.review_id))


def test_eda_helpers(clean_frame):
    ratings = eda.rating_summary(clean_frame)
    assert sum(ratings["counts"].values()) == len(clean_frame)
    assert ratings["imbalance_ratio_max_over_min"] >= 1
    assert eda.length_summary(clean_frame)["words_median"] > 0
    assert not eda.top_ngrams(clean_frame, 1).empty
    vol = eda.monthly_volume(clean_frame)
    assert vol.n_reviews.sum() == len(clean_frame)


def test_eda_cli_produces_report_and_figures(clean_frame, patched_config):
    assert eda.run(check_prefix=True) == 0
    report = (patched_config.EDA_DIR / "eda_report.md").read_text(encoding="utf-8")
    assert "Relevance" in report and "Rating distribution" in report
    assert (eda.FIG_DIR / "rating_distribution.png").exists()
    assert (patched_config.EDA_DIR / "eda_summary.json").exists()
