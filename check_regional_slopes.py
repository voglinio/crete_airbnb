"""Extra check: should the effects of the coast and the pool differ by region?

Output: regional_slopes_splits.csv and regional_slopes_full.csv (Section 4.6)
        heraklion_coast.csv (Section 5.1)
"""

import os

import numpy as np
import pandas as pd

import config
from error_tests import koenker_p
from evaluation import PREFERRED, evaluate, random_split
from features import COLUMN, load_data, region_of, standardise
from spatial_models import (
    find_neighbours,
    fit_preferred,
    fit_with_variance,
    neighbour_weights,
    predict_each_from_others,
    price_standard_errors,
    r_squared,
)

CITY = "Ηρακλείου"  # the municipality of the city of Heraklion
COAST, POOL = COLUMN["ln_coast"], COLUMN["private_pool"]
OTHER_UNITS = list(config.REGIONS)[1:]  # compared with the first one, Chania


def build_price_tables(data, region):
    """Return the columns of the price equation in three versions of the model."""
    units = np.column_stack([(region == unit).astype(float) for unit in OTHER_UNITS])
    slopes = [units * data.X[:, [COAST]], units * data.X[:, [POOL]]]
    return {
        "Preferred model": data.X,
        "With regional levels": np.column_stack([data.X, units]),
        "With regional levels and slopes": np.column_stack([data.X, units, *slopes]),
    }


def compare_on_new_listings(data, tables):
    """Run the three versions on the 20 random splits."""
    rows = []
    for seed in config.REPEATED_SPLITS:
        is_new = random_split(len(data), seed)
        for name, X in tables.items():
            [result], _ = evaluate(data, is_new, [PREFERRED], X=X)
            row = {"split": seed, "model": name}
            row.update({key: result[key] for key in ["R2", "coverage"]})
            for test in ["p_features", "p_White", "p_area", "I_e2", "p_e2"]:
                row[test] = result["new_" + test]
            rows.append(row)
    return pd.DataFrame(rows)


def fit_on_full_sample(data, tables):
    """Run the three versions on all the listings."""
    W = neighbour_weights(data.xy)
    _, neighbours = find_neighbours(data.xy)
    rows = []
    for name, X in tables.items():
        model = fit_with_variance(data.y, X, standardise(data.X), W, neighbours)
        se = price_standard_errors(model, X, W, data.squares)
        rows.append(
            {
                "model": name,
                "sentiment": model.b[COLUMN["sentiment"]],
                "se_s": se[COLUMN["sentiment"]],
                "amenities": model.b[COLUMN["ln_amenities"]],
                "lam": model.lam,
                "theta": model.variance.coefficients[-1],
                "R2": r_squared(data.y, predict_each_from_others(data.y, X, model, W)),
                "p_area": koenker_p(model.balanced_errors, data.areas),
            }
        )
    return pd.DataFrame(rows)


def coast_effect(data, inside):
    """Price difference (%) of the first kilometre from the coast, with its 95% interval."""
    X = data.X[inside]
    model, W = fit_preferred(data.y[inside], X, data.xy[inside])
    b = model.b[COAST]
    se = price_standard_errors(model, X, W, data.squares[inside])[COAST]

    def percent(value):
        return 100 * (2**value - 1)  # ln(1 + 1 km) = ln 2

    return {
        "n": int(inside.sum()),
        "one_km_%": percent(b),
        "low": percent(b - 1.96 * se),
        "high": percent(b + 1.96 * se),
    }


def main():
    data, _, _ = load_data()
    municipality = data.listings["neighbourhood_cleansed"]
    region = region_of(municipality).fillna("Rethymno").values  # Amari is in Rethymno
    tables = build_price_tables(data, region)

    splits = compare_on_new_listings(data, tables)
    splits.to_csv(os.path.join(config.RESULTS, "regional_slopes_splits.csv"), index=False)
    by_model = splits.groupby("model")
    print("\nAverages over 20 splits:")
    print(by_model[["R2", "coverage", "I_e2"]].mean().round(4).to_string())
    print("\nSplits (of 20) in which the test finds no problem:")
    tests = by_model[["p_e2", "p_area", "p_features"]]
    print(tests.agg(lambda p: (p > 0.05).sum()).to_string())

    full = fit_on_full_sample(data, tables)
    full.to_csv(os.path.join(config.RESULTS, "regional_slopes_full.csv"), index=False)
    print("\nFull sample:")
    print(full.round(4).to_string(index=False))

    # Is the coast less important in Heraklion because of the city?
    unit = region == "Heraklion"
    city = (municipality == CITY).values
    groups = {
        "regional unit": unit,
        "without the city municipality": unit & ~city,
        "city municipality only": city,
    }
    heraklion = pd.DataFrame({name: coast_effect(data, g) for name, g in groups.items()}).T
    heraklion.to_csv(os.path.join(config.RESULTS, "heraklion_coast.csv"))
    print("\nThe coast in Heraklion:")
    print(heraklion.round(1).to_string())


if __name__ == "__main__":
    main()
