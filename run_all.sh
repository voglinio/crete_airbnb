#!/bin/sh
# Run the whole study.
# Steps 1 and 2 are skipped when their results are already in data/.
set -e
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1  # faster: the models work with many small tables

[ -f data/review_languages.csv.gz ] || python step1_languages.py
[ -f data/review_stars.csv.gz ] || python step2_score_reviews.py
python step3_distances.py
python step4_models.py
python step5_regions.py
python step6_figures.py
