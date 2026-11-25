# Exploratory data analysis report

Generated from `reviews_clean.parquet`. All numbers are computed from the data.

## Sample size

- Reviews after cleaning: **34,143** across **10** products (2007-11-19 to 2023-03-22).
- *Relevance:* sets the budget for BERTopic, transformer inference and the annotation sample.

## Rating distribution and class imbalance

- Counts per star: {1: 3724, 2: 2084, 3: 2624, 4: 4462, 5: 21249}; max/min ratio **10.2**.
- Coarse proxy (1-2 / 3 / 4-5): {'negative (1-2)': 5808, 'neutral (3)': 2624, 'positive (4-5)': 25711}.
- *Relevance:* ratings are a stratification variable only, never aspect labels. Strong skew toward 5 stars means negative aspect mentions are rare, so per-class F1 (not accuracy) must be reported and the annotation sample uses equal allocation per star.

![rating distribution](../figures/eda/rating_distribution.png)

## Review length

- Words per review: median **25.0**, 5th-95th percentile 5.0-150.0.
- *Relevance:* long reviews mix many aspects, which is why topic discovery runs at sentence level and why the annotation pool is capped at 120 words.

## Frequent words and phrases

- Top unigrams: not, but, great, one, use, love, very, good, would, like.
- Top bigrams: fire stick, sound quality, works great, but not, easy use, easy set, would not, echo dot, fire tv, not work.
- *Relevance:* first look at the real aspect vocabulary; the BERTopic topics are compared against these terms. Generic words ("great", "good") indicate sentiment, not aspects.

## Review volume over time

- Months with at least 30 reviews: **111 of 160**.
- *Relevance (RQ5):* aspect-level monthly trends need enough reviews per month; thin months are pooled into quarters or flagged, because small samples produce swings that are noise.

## Missing values (raw sample)

|                   |   missing |   empty_string |   missing_pct |
|:------------------|----------:|---------------:|--------------:|
| review_id         |         0 |              0 |             0 |
| parent_asin       |         0 |              0 |             0 |
| asin              |         0 |              0 |             0 |
| user_id           |         0 |              0 |             0 |
| rating            |         0 |              0 |             0 |
| title             |         0 |              0 |             0 |
| text              |         0 |              0 |             0 |
| timestamp         |         0 |              0 |             0 |
| verified_purchase |         0 |              0 |             0 |
| helpful_vote      |         0 |              0 |             0 |

- *Relevance:* the loader already drops reviews without text, rating or timestamp, so the table mainly documents data quality for the dataset section of the report.

## Representativeness of the scanned prefix

- Reviews per year in the scanned prefix: {1998: 1, 1999: 14, 2000: 126, 2001: 278, 2002: 416, 2003: 592, 2004: 869, 2005: 1457, 2006: 2532, 2007: 5995, 2008: 7802, 2009: 11031, 2010: 18573, 2011: 31582, 2012: 51952, 2013: 113010, 2014: 181142, 2015: 261935, 2016: 300316, 2017: 288106, 2018: 294029, 2019: 352491, 2020: 365267, 2021: 342984, 2022: 297289, 2023: 69326}.
- *Relevance:* the file was read from its start. If these years are concentrated in a few years, the sample is not representative of the category and this must be stated as a limitation (or the time-windowed variant used).
