# Airbnb prices in Crete: code

Code for the paper "What guests write and where they stay: review sentiment, coastal distance and Airbnb prices in Crete" (Kostalis, Giotis and Vogklis).

The model explains the price of a listing with twelve features, lets neighbouring listings share what the features miss (spatial error, GMM), and also explains how large the error is in each place, so that the errors are comparable across the island.

## Run it

1. Install Python 3.11 or later (tested with 3.13), then `pip install -r requirements.txt`.
2. Put the two raw files in `data/`: `listings.csv.gz` and `reviews.csv.gz`. They are not in this zip because of their size and because they hold guests' texts and names.
3. Run `sh run_all.sh`, or the steps one by one (this also works on Windows):

| Step | File | What it does | Time |
|---|---|---|---|
| 1 | `step1_languages.py` | finds the language of each review | several minutes |
| 2 | `step2_score_reviews.py` | gives each review 1 to 5 stars from its text | about 3 hours |
| 3 | `step3_distances.py` | distance of each listing to the coast | seconds |
| 4 | `step4_models.py` | all models, preferred model, robustness, 20 random splits | about 7 minutes |
| 5 | `step5_regions.py` | errors and effects by municipality and region | about 3 minutes |
| 6 | `step6_figures.py` | the three figures | seconds |
| optional | `check_unseen_owners.py` | the check on unseen owners in the limitations | about 1 minute |
| optional | `check_regional_slopes.py` | regional slopes and the coast in Heraklion (Sections 4.6 and 5.1) | about 5 minutes |
| optional | `check_reviews.py` | long reviews and dropped listings (Sections 3.1 and 4.6); needs `data/reviews.csv.gz` | about 3 minutes |

Times are for a computer with two processor cores and no graphics card.

**Steps 1 and 2 are already done for Crete:** their results are in `data/`, so `run_all.sh` starts from step 3. If you run step 2 again, it first downloads the sentiment model (about 170 MB) from Hugging Face. It can be stopped and started again. New scores will differ slightly from the ones given here, because the 8-bit model rounds a little differently when reviews are grouped differently (in a test of 300 reviews: correlation 0.99, average difference 0.04 stars). To get the numbers of the paper exactly, use the scores in `data/`.

## Where each table and figure comes from

| In the paper | File in `results/` |
|---|---|
| Sample and Table of descriptives | `sample_flow.csv`, `descriptives.csv` |
| Table 3, all models | `models.csv` |
| Table 4, heteroskedasticity | `models.csv`, `repeated_splits.csv`, `calibration.csv` |
| Table 5, regions | `regions_table.csv`, `effects_by_region.csv`, `errors_by_municipality.csv` |
| Table 6, explained variation | `explained_variation.json`, `own_contribution.csv` |
| Table 7, effects | `coefficients.csv` |
| Table 8, robustness | `robustness.csv` |
| Limitations, unseen owners | `unseen_owners.csv` |
| Section 4.6, regional slopes | `regional_slopes_splits.csv`, `regional_slopes_full.csv` |
| Section 5.1, Heraklion | `heraklion_coast.csv` |
| Sections 3.1 and 4.6, reviews | `long_reviews.csv`, `dropped_listings.csv` |
| Table A1, variance equation | `coefficients.csv` (columns `gamma`) |
| Figures 1 to 3 | `figure1_map.png`, `figure2_error_spread.png`, `figure3_effects.png` |

In `models.csv` and `repeated_splits.csv`, columns that start with `est_` are tests on the listings used to fit the model and those with `new_` are tests on new listings. In `coefficients.csv`, `b` is the effect on the log price and `gamma` the effect on the log error variance (features standardised).

## Repeat it in another place

1. Replace the two raw files in `data/`.
2. Replace `data/crete_shoreline_osm.gpkg` with land polygons of the new place.
3. Delete `data/review_languages.csv.gz`, `data/review_stars.csv.gz` and `data/distances.csv`.
4. Edit `config.py`: map projection, regions, map labels and check-in date.
5. Run all the steps. The numbers of Crete should not be carried over: estimate them again. Check the ranges of the axes and colours in `step6_figures.py` too.

## How the code is organised

Each step is one file that you can run. The steps share these modules:

| File | What it holds | Section of the paper |
|---|---|---|
| `config.py` | all the settings | |
| `sample.py` | which listings are kept | 3.1 |
| `features.py` | the price, the twelve features and the areas | 3.2 |
| `spatial_models.py` | neighbours, the models, the variance equation, forecasts | 3.3, 3.4 |
| `error_tests.py` | the tests of the errors | 3.5 |
| `evaluation.py` | comparison of the models on new listings | 3.5 |
| `text_tools.py` | cleaning and splitting the text of the reviews | 3.2 |

To understand the method, start with `fit_with_variance` in `spatial_models.py`: it is the preferred model, equations (1) to (5) of the paper. Then read `evaluate` in `evaluation.py`, which checks a model on new listings.

Names used in the code: `y` is the logarithm of the price, `X` the features of the price equation, `Z` the same features standardised for the variance equation, `W` the weights of the neighbours, `lam` is λ, and `rho` is the coefficient of the spatial lag.

## Sources

- Sentiment model: `nlptown/bert-base-multilingual-uncased-sentiment` (MIT licence), 8-bit version by Xenova on Hugging Face
- Shoreline: © OpenStreetMap contributors (ODbL)
- GMM estimator: `spreg` (PySAL)
