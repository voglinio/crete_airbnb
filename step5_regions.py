"""Step 5. Are the effects the same everywhere in Crete? (Section 4.4, "By region")

The preferred model is fitted separately in each regional unit.

Output: effects_by_region.csv: coefficients and standard errors
        regions_table.csv:     the same effects as price differences in %
"""

import os

import numpy as np
import pandas as pd
from scipy import stats

import config
from features import FEATURES, load_data, region_of
from spatial_models import fit_preferred, price_standard_errors

UNITS = list(config.REGIONS)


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
    A p-value below 0.05 means that the effect differs between regions.
    """
    weight = 1 / se**2
    average = (weight * b).sum(axis=1) / weight.sum(axis=1)
    Q = (weight * b.sub(average, axis=0) ** 2).sum(axis=1)
    return pd.Series(stats.chi2.sf(Q, b.shape[1] - 1), index=b.index)


def make_table(b, p_same):
    """Turn the main effects into price differences in %."""
    doubled = np.log(2)  # a doubled count, or ln(1 + 1 km) for the coast
    effects = {
        "Review sentiment, one SD better": ("sentiment", 1),
        "Amenities, twice as many": ("ln_amenities", doubled),
        "One kilometre from the coast": ("ln_coast", doubled),
        "Private pool": ("private_pool", 1),
    }
    rows = {}
    for label, (feature, change) in effects.items():
        rows[label] = 100 * (np.exp(b.loc[feature] * change) - 1)
        rows[label]["p_same_everywhere"] = p_same[feature]
    return pd.DataFrame(rows).T


def main():
    os.makedirs(config.RESULTS, exist_ok=True)
    data, _, _ = load_data()
    region = region_of(data.listings["neighbourhood_cleansed"])
    print("Listings:", region.value_counts()[UNITS].to_dict())

    effects = fit_each_region(data, region)
    effects.to_csv(os.path.join(config.RESULTS, "effects_by_region.csv"), index=False)
    b = effects.pivot(index="feature", columns="region", values="b").loc[FEATURES, UNITS]
    se = effects.pivot(index="feature", columns="region", values="se").loc[FEATURES, UNITS]

    table = make_table(b, test_same_effect(b, se))
    table.to_csv(os.path.join(config.RESULTS, "regions_table.csv"))
    print("\nPrice differences in %")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
