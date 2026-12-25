"""Step 5. Does the model work everywhere in Crete? (Section 4.3 and Table 5)

Output: errors_by_municipality.csv, effects_by_region.csv and regions_table.csv
"""

import os

import numpy as np
import pandas as pd
from scipy import stats

import config
from evaluation import PLAIN_GMM, PREFERRED, evaluate, random_split, share_inside_range
from features import FEATURES, load_data, region_of
from spatial_models import fit_preferred, price_standard_errors

UNITS = list(config.REGIONS)


def collect_forecast_errors(data, region):
    """Collect the errors on new listings over the 20 splits, relative to their expected size."""
    tables = []
    for seed in config.REPEATED_SPLITS:
        is_new = random_split(len(data), seed)
        _, forecasts = evaluate(data, is_new, [PLAIN_GMM, PREFERRED])
        for name, label in [(PLAIN_GMM, "plain GMM"), (PREFERRED, "preferred")]:
            errors, sd = forecasts[name]
            table = pd.DataFrame(
                {
                    "model": label,
                    "muni": data.listings["area"].values[is_new],
                    "region": region.values[is_new],
                    "relative_error": errors / sd,
                }
            )
            tables.append(table)
    return pd.concat(tables)


def summarise_by_municipality(data, errors):
    """Compare the actual with the expected size of the errors in each municipality.

    ratio: actual / expected size of the errors (1 is perfect)
    cover: share of new prices inside the 95% range
    """
    grouped = errors.groupby(["muni", "model"])["relative_error"]
    table = grouped.agg(ratio="std", cover=share_inside_range).unstack()
    table.columns = [f"{measure} {model}" for measure, model in table.columns]
    table.insert(0, "listings", data.listings.groupby("area").size())
    return table.sort_values("listings", ascending=False)


def fit_each_region(data, region):
    """Fit the preferred model separately in each regional unit."""
    rows = []
    for unit in UNITS:
        inside = (region == unit).values
        X = data.X[inside]
        model, W = fit_preferred(data.y[inside], X, data.xy[inside])
        se = price_standard_errors(model, X, W, data.squares[inside])
        for number, feature in enumerate(FEATURES, start=1):
            rows.append(
                {"region": unit, "feature": feature, "b": model.b[number], "se": se[number]}
            )
    return pd.DataFrame(rows)


def test_same_effect(b, se):
    """Is each effect the same in all the regions? Returns one p-value per feature.

    The test compares each regional effect with their weighted average (Cochran's Q).
    """
    weight = 1 / se**2
    average = (weight * b).sum(axis=1) / weight.sum(axis=1)
    Q = (weight * b.sub(average, axis=0) ** 2).sum(axis=1)
    return pd.Series(stats.chi2.sf(Q, b.shape[1] - 1), index=b.index)


def make_table_5(region, errors, b):
    """Put the errors and the effects of each regional unit in one table."""

    def coverage(model):
        chosen = errors[errors["model"] == model]
        shares = chosen.groupby("region")["relative_error"].apply(share_inside_range)
        return (100 * shares).round(1)

    def price_difference(feature, change=1.0):
        """Price difference in % when the feature rises by `change`."""
        return (100 * (np.exp(b.loc[feature] * change) - 1)).round(1)

    doubled = np.log(2)  # a doubled count, or ln(1 + 1 km) for the coast
    rows = {
        "Listings": region.value_counts(),
        "New prices inside the 95% range (%)": coverage("preferred"),
        "The same with plain GMM (%)": coverage("plain GMM"),
        "Review sentiment, one SD better (%)": price_difference("sentiment"),
        "Amenities, twice as many (%)": price_difference("ln_amenities", doubled),
        "One kilometre from the coast (%)": price_difference("ln_coast", doubled),
        "Private pool (%)": price_difference("private_pool"),
    }
    return pd.DataFrame(rows).T[UNITS]


def main():
    os.makedirs(config.RESULTS, exist_ok=True)
    data, _, _ = load_data()
    region = region_of(data.listings["neighbourhood_cleansed"])

    errors = collect_forecast_errors(data, region)
    by_municipality = summarise_by_municipality(data, errors)
    by_municipality.to_csv(os.path.join(config.RESULTS, "errors_by_municipality.csv"))
    print("\nErrors by municipality")
    print(by_municipality.round(3).to_string())

    effects = fit_each_region(data, region)
    effects.to_csv(os.path.join(config.RESULTS, "effects_by_region.csv"), index=False)
    b = effects.pivot(index="feature", columns="region", values="b").loc[FEATURES, UNITS]
    se = effects.pivot(index="feature", columns="region", values="se").loc[FEATURES, UNITS]
    print("\nEffects by region")
    print(b.assign(p_same_everywhere=test_same_effect(b, se)).round(3).to_string())

    table_5 = make_table_5(region, errors, b)
    table_5.to_csv(os.path.join(config.RESULTS, "regions_table.csv"))
    print("\nTable 5")
    print(table_5.to_string())


if __name__ == "__main__":
    main()
