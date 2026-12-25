"""Step 4. The models of the paper (Tables 1, 3, 4, 6, 7, 8 and A1).

Input:  the raw listings and the files made by steps 1, 2 and 3
Output: tables in results/ (the README says which file belongs to which table)
"""

import itertools
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

import config
from error_tests import all_tests, koenker_p, lagrange_multiplier_tests, morans_i, white_p
from evaluation import (
    ALL_MODELS,
    GMM_FEATURES,
    PLAIN_GMM,
    PREFERRED,
    evaluate,
    random_split,
    share_inside_range,
)
from features import FEATURES, load_data, standard_score, standardise, table_with_constant
from spatial_models import (
    fit_ols,
    fit_preferred,
    neighbour_weights,
    predict_each_from_others,
    price_standard_errors,
    r_squared,
    variance_standard_errors,
)

# Groups of features in Table 6
FEATURE_GROUPS = {
    "Size and type": ["ln_capacity", "ln_bedrooms", "ln_bathrooms", "villa", "entire_home"],
    "Comfort": ["ln_amenities", "private_pool", "sea_view"],
    "Reviews and status": ["sentiment", "ln_reviews", "superhost"],
    "Distance to the coast": ["ln_coast"],
}


def save(table, filename, index=False):
    """Save a table in the results folder and show it."""
    table.to_csv(os.path.join(config.RESULTS, filename), index=index)
    print(f"\n--- {filename}")
    print(table.round(3).to_string(index=index), flush=True)


# ----------------------------------------------------------------------
# Table 1
# ----------------------------------------------------------------------
def describe_sample(data, reviews, selection_steps):
    """The steps of the selection and the description of the variables."""
    save(selection_steps, "sample_flow.csv")

    columns = {
        "price": "price",
        "sentiment": "text",
        "km": "km",
        "reviews": "number_of_reviews",
        "amenities": "n_amenities",
        "capacity": "accommodates",
        "bedrooms": "bedrooms",
        "bathrooms": "n_bathrooms",
        "private_pool": "private_pool",
        "sea_view": "sea_view",
        "villa": "villa",
        "entire_home": "entire_home",
        "superhost": "superhost",
    }
    description = data.listings[list(columns.values())].agg(
        ["mean", "std", "median", "min", "max"]
    )
    description = description.T.rename(columns={"std": "sd"})
    description.index = list(columns)
    save(description, "descriptives.csv", index=True)

    ratings = data.listings[["text", "review_scores_rating"]]
    print("\nReviews scored:", len(reviews))
    print(reviews["lang"].value_counts().to_string())
    print(
        "Rank correlation with the star rating:", round(ratings.corr("spearman").iloc[0, 1], 2)
    )


# ----------------------------------------------------------------------
# Tables 3 and 4
# ----------------------------------------------------------------------
def compare_all_models(data):
    """Table 3: the twelve models on one random split."""
    is_new = random_split(len(data), config.MAIN_SPLIT)
    results, forecasts = evaluate(data, is_new, ALL_MODELS)
    save(pd.DataFrame(results), "models.csv")

    # Lag or error? The tests use the errors of OLS on the known listings.
    known = ~is_new
    X = standardise(data.X, rows=known)[known]
    W = neighbour_weights(data.xy[known])
    ols = fit_ols(data.y[known], X)
    tests = lagrange_multiplier_tests(data.y[known], X, W, ols.b, ols.errors)
    print("\nLagrange multiplier tests:", {name: round(v, 1) for name, v in tests.items()})
    return forecasts


def compare_expected_and_actual_errors(forecasts):
    """Figure 2b: sort the new listings by expected error and compare in five groups."""
    plain_errors, plain_sd = forecasts[PLAIN_GMM]
    errors, sd = forecasts[PREFERRED]
    rank = np.argsort(np.argsort(sd))
    group = rank * 5 // len(sd)
    random = np.random.default_rng(3)

    rows = []
    for number in range(5):
        chosen = group == number
        # 2,000 random samples show how certain the actual spread is (bootstrap).
        spreads = [random.choice(errors[chosen], chosen.sum()).std() for _ in range(2000)]
        rows.append(
            {
                "fifth": number + 1,
                "expected": np.sqrt((sd[chosen] ** 2).mean()),
                "actual": errors[chosen].std(),
                "lo": np.percentile(spreads, 2.5),
                "hi": np.percentile(spreads, 97.5),
                "constant": np.sqrt((plain_sd[chosen] ** 2).mean()),
                "cover_constant": share_inside_range((plain_errors / plain_sd)[chosen]),
                "cover_model": share_inside_range((errors / sd)[chosen]),
            }
        )
    save(pd.DataFrame(rows), "calibration.csv")


def repeat_with_random_splits(data):
    """Table 4: three GMM models on 20 random splits."""
    rows = []
    for seed in config.REPEATED_SPLITS:
        is_new = random_split(len(data), seed)
        results, _ = evaluate(data, is_new, [PLAIN_GMM, GMM_FEATURES, PREFERRED])
        rows += [{"split": seed, **result} for result in results]
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(config.RESULTS, "repeated_splits.csv"), index=False)

    by_model = table.groupby("model")
    passed = by_model[["est_p_area", "new_p_area", "new_p_features"]].agg(
        lambda p: (p > 0.05).sum()
    )
    print("\n--- repeated_splits.csv")
    print("Splits (of 20) in which the test finds no problem:")
    print(passed.to_string())
    print("Averages:")
    print(by_model[["R2", "coverage", "est_I_e2", "new_I_e2"]].mean().round(3).to_string())


# ----------------------------------------------------------------------
# Tables 7 and A1
# ----------------------------------------------------------------------
def estimate_on_full_sample(data):
    """Table 7 (price equation) and Table A1 (variance equation)."""
    model, W = fit_preferred(data.y, data.X, data.xy)
    b_se = price_standard_errors(model, data.X, W, data.squares)
    g = model.variance.coefficients
    g_se = variance_standard_errors(model, data.squares)

    # b: effect on ln price. gamma: effect on ln error variance (features standardised).
    table = pd.DataFrame(
        {
            "b": model.b,
            "se": b_se,
            "p": 2 * stats.norm.sf(np.abs(model.b / b_se)),
            "gamma": g[:-1],
            "gamma_se": g_se[:-1],
        },
        index=["const"] + FEATURES,
    )
    table.loc["lambda", ["b", "se"]] = [model.lam, model.lam_se]
    table.loc["theta", ["gamma", "gamma_se"]] = [g[-1], g_se[-1]]
    save(table, "coefficients.csv", index=True)

    predicted = data.X @ model.b
    with_neighbours = predict_each_from_others(data.y, data.X, model, W)
    expected_sd = model.variance.expected_sd()
    tests = all_tests(model.balanced_errors, data.X, predicted, data.areas, W)
    print("\nR2, features only:", round(r_squared(data.y, predicted), 3))
    print("R2, with neighbours:", round(r_squared(data.y, with_neighbours), 3))
    print("Moran's I of ln price:", round(morans_i(data.y, W), 3))
    print("Expected error, 10th, 50th and 90th percentile:")
    print(np.quantile(expected_sd, [0.1, 0.5, 0.9]).round(3))
    print("Tests:", {name: round(float(value), 3) for name, value in tests.items()})

    # What the maps and curves of step 6 need
    figure_data = data.listings[["x", "y", "price", "km", "sentiment"]].copy()
    figure_data["expected_sd"] = expected_sd
    figure_data.to_csv(os.path.join(config.RESULTS, "figure_data.csv"), index=False)


# ----------------------------------------------------------------------
# Table 6
# ----------------------------------------------------------------------
def r_squared_of(data, columns):
    """R2 of a simple regression with these features."""
    if not columns:
        return 0.0
    X = table_with_constant(data.listings, columns)
    b = np.linalg.lstsq(X, data.y, rcond=None)[0]
    return r_squared(data.y, X @ b)


def explain_variation(data):
    """Table 6: how much each group of features explains.

    The contribution of a group depends on which groups are already in the model. We
    average it over all the orders in which the groups can enter (Shapley values).
    """
    names = list(FEATURE_GROUPS)
    n_groups = len(names)

    def r2_of_groups(groups):
        return r_squared_of(data, [f for name in groups for f in FEATURE_GROUPS[name]])

    shares = {}
    for name in names:
        others = [other for other in names if other != name]
        share = 0.0
        for size in range(n_groups):
            # Share of the orders in which exactly `size` groups enter before this one
            weight = (
                math.factorial(size)
                * math.factorial(n_groups - 1 - size)
                / math.factorial(n_groups)
            )
            for before in itertools.combinations(others, size):
                gain = r2_of_groups(before + (name,)) - r2_of_groups(before)
                share += weight * gain
        shares[name] = share

    with open(os.path.join(config.RESULTS, "explained_variation.json"), "w") as file:
        json.dump(shares, file, indent=2)
    print("\n--- explained_variation.json")
    print({name: round(share, 3) for name, share in shares.items()})

    # What each feature adds to a model that already has the other eleven
    full = r_squared_of(data, FEATURES)
    own = {f: full - r_squared_of(data, [g for g in FEATURES if g != f]) for f in FEATURES}
    save(
        pd.Series(own, name="r2_lost_without_it").to_frame(), "own_contribution.csv", index=True
    )


# ----------------------------------------------------------------------
# Table 8
# ----------------------------------------------------------------------
def check_variant(data, name, columns=FEATURES, keep=None, k=config.N_NEIGHBOURS):
    """Fit the preferred model with other features, listings or neighbours.

    The first two columns must be the sentiment and the distance to the coast.
    """
    keep = np.ones(len(data), bool) if keep is None else np.asarray(keep)
    y, xy = data.y[keep], data.xy[keep]
    X = table_with_constant(data.listings, columns)[keep]

    # A feature that is the same for all the kept listings must leave the model.
    varies = X.std(axis=0) > 0
    varies[0] = True  # but the constant stays
    X = X[:, varies]

    model, W = fit_preferred(y, X, xy, k)
    se = price_standard_errors(model, X, W, data.squares[keep])
    predicted = X @ model.b
    return {
        "variant": name,
        "n": int(keep.sum()),
        "sentiment": model.b[1],
        "se_s": se[1],
        "coast": model.b[2],
        "se_c": se[2],
        "lam": model.lam,
        "theta": model.variance.coefficients[-1],
        "R2": r_squared(y, predict_each_from_others(y, X, model, W)),
        "p_area": koenker_p(model.balanced_errors, data.areas[keep]),
        "p_White": white_p(model.balanced_errors, predicted),
    }


def check_robustness(data):
    """Table 8: does the result hold under other choices?"""
    listings = data.listings

    # Other versions of the features
    listings["late"] = (listings["checkin"] >= config.LATE_CHECKIN).astype(float)
    listings["sentiment_centred"] = standard_score(listings["text_centred"])
    enough_english = listings["n_english"] >= config.MIN_REVIEWS
    english_score = listings["text_english"].where(enough_english)
    listings["sentiment_english"] = standard_score(english_score).fillna(0)
    rating = listings["review_scores_rating"]
    listings["star_rating"] = standard_score(rating.fillna(rating.mean()))

    def without(name):
        return [feature for feature in FEATURES if feature != name]

    def between_percentiles_1_and_99(values):
        low, high = np.quantile(values, [0.01, 0.99])
        return (values >= low) & (values <= high)

    # Price that the features alone would predict
    expected = data.X @ np.linalg.lstsq(data.X, data.y, rcond=None)[0]

    variants = {
        "Preferred model": {},
        "8 nearest neighbours": dict(k=8),
        "20 nearest neighbours": dict(k=20),
        "At least 10 scored reviews": dict(keep=listings["n_text"] >= 10),
        "English reviews only": dict(
            columns=["sentiment_english"] + without("sentiment"), keep=enough_english
        ),
        "Sentiment centred by language": dict(
            columns=["sentiment_centred"] + without("sentiment")
        ),
        "Entire homes only": dict(keep=listings["entire_home"] == 1),
        "Check-in September-October 2026 only": dict(
            keep=listings["checkin"] < config.LATE_CHECKIN
        ),
        "Late check-in as a control": dict(columns=FEATURES + ["late"]),
        "Number of reviews left out": dict(columns=without("ln_reviews")),
        "Sea view left out": dict(columns=without("sea_view")),
        "Star rating added": dict(columns=FEATURES + ["star_rating"]),
        "Lowest and highest 1% of actual prices removed": dict(
            keep=between_percentiles_1_and_99(listings["price"])
        ),
        "Lowest and highest 1% of expected prices removed": dict(
            keep=between_percentiles_1_and_99(expected)
        ),
    }
    rows = [check_variant(data, name, **options) for name, options in variants.items()]
    save(pd.DataFrame(rows), "robustness.csv")


# ----------------------------------------------------------------------
def main():
    os.makedirs(config.RESULTS, exist_ok=True)
    data, reviews, selection_steps = load_data()

    describe_sample(data, reviews, selection_steps)
    forecasts = compare_all_models(data)
    compare_expected_and_actual_errors(forecasts)
    estimate_on_full_sample(data)
    explain_variation(data)
    check_robustness(data)
    repeat_with_random_splits(data)


if __name__ == "__main__":
    main()
