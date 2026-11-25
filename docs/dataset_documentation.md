# Dataset documentation: Amazon Reviews 2023 (Electronics)

Facts below were read from the dataset page (<https://amazon-reviews-2023.github.io/>) on
2026-11-25. Items marked **TO VERIFY** were checked against the real files; the answers are in the last
section, "Verified on the real data".

## Source and citation

- Provider: McAuley Lab, UCSD.
- Raw review file for the category (gzip, one JSON record per line):
  `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Electronics.jsonl.gz`
- Size from the dataset page: Electronics lists 18.3M users, 1.6M items, 43.9M ratings. The page
  gives no file sizes.
- Citation requested by the providers: Y. Hou, J. Li, Z. He, A. Yan, X. Chen and J. McAuley,
  "Bridging Language and Items for Retrieval and Recommendation," arXiv:2403.03952, 2024.
  (Check the exact reference on arXiv before putting it in the report's reference list.)
- Licence / terms of use: **the dataset page states none.** Check the page and the GitHub
  repository again before submission, and state in the report that the data is used for
  non-commercial academic research.

## Fields used

`rating`, `title`, `text`, `asin`, `parent_asin`, `user_id`, `timestamp`, `verified_purchase`,
`helpful_vote`. The page's sample record spells two fields differently from its field table
(`sort_timestamp`, `helpful_votes`); the loader accepts both.

- `timestamp`: described as unix time, but the sample value has 13 digits, which looks like
  milliseconds. The loader detects seconds versus milliseconds per value. **TO VERIFY** on
  the real file (the EDA date range will expose a wrong unit immediately).
- Reviews carry no product name. `parent_asin` groups variants of one product; product titles
  are in a separate (very large) metadata file that this project does not download.

## Collection procedure

1. `python -m src.data_loader scan` streams the first `MAX_LINES_SCAN` (default 3,000,000)
   lines of the category file over HTTPS and stops, so the full file is never downloaded.
   The prefix is cached in `data/raw/`.
2. The same step writes `outputs/eda/product_candidates.csv`: per product, review count, date
   span, three sample review titles and the eight most frequent words (to recognise what the
   product is).
3. `python -m src.data_loader extract` takes the products that have at least
   `MIN_REVIEWS_PER_PRODUCT` (1,000) reviews spanning at least `MIN_SPAN_YEARS` (3), keeps the
   `N_PRODUCTS` (10) most reviewed, caps each at `TARGET_MAX_REVIEWS / N_PRODUCTS` reviews by
   seeded random downsampling, and records everything in
   `data/processed/selected_products.json`.
   You may instead pass `--asins` to choose products yourself after reading the candidate
   report; do this if you want a coherent product group (for example only earbuds).

## Sampling decisions and known limitations

- **Prefix bias (TO VERIFY).** Reading from the start of the file is only representative if the
  file is not ordered by user, product or time. `python -m src.eda --check-prefix` reports the
  reviews-per-year histogram of the prefix. If it is concentrated in a few years, either use
  the time-windowed variant on a larger scan or state this as a limitation.
- **Popularity bias.** Products with 1,000+ reviews are popular products; results may not
  generalise to long-tail products.
- **Duplicates.** Exact duplicate texts within a product are removed after normalisation.
- **English only**, detected automatically (langdetect if installed, otherwise a lenient
  heuristic). Detection is unreliable on very short texts, which are kept.
- **Ratings are not aspect labels.** They are used only for stratification and descriptive EDA.
- **Verified and unverified purchases are both kept**; the `verified_purchase` flag is
  retained so a sensitivity check is possible.

## Verified on the real data (run of 2026-11-25)

- **Scan:** 3,000,000 lines read (465 MB gzip cache), 2,999,115 usable, 885 skipped as
  malformed or incomplete; 497,122 distinct `parent_asin` values.
- **Timestamp unit:** resolved. Values are milliseconds; the per-value detection produces dates
  from 1998 to 2023 in the prefix and 2007-11-19 to 2023-03-22 in the sample, with no
  impossible years.
- **Prefix bias:** reviews per year in the prefix rise from a handful in 1998-2004 to
  about 300,000-365,000 per year in 2016-2022 (69,326 in the partial year 2023), which mirrors
  the growth of Amazon itself. The prefix is not concentrated in a few years, so the
  prefix sample is usable; it is still not a random sample of the category (state this).
- **Selected products** (automatic, `selected_products.json`): the 10 most-reviewed eligible
  products. Judging from their frequent review terms (there are no product names), these are
  three Fire TV Stick versions, two Echo Dot versions, a Fire/Kindle tablet, two headphone or
  earbud models, a Wi-Fi router and a Fitbit. Each was capped at 4,000 reviews
  (40,000 total).
- **Cleaning** (`cleaning_report.json`): 40,000 -> 34,143 reviews (5,456 too short,
  44 duplicates within product, 357 non-English); 121,051 sentences.
- **Ratings:** 1-5 stars = 3,724 / 2,084 / 2,624 / 4,462 / 21,249 (62% five-star).
