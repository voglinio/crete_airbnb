"""Extra check: does the model work for owners it has never seen? (Section 5.4, Scope)

All the listings of one fifth of the owners are held back at a time. The owner number
only decides which listings are held back. It is not used in any model.

Output: unseen_owners.csv
"""

import os

import numpy as np
import pandas as pd

import config
from evaluation import PLAIN_GMM, PREFERRED, evaluate
from features import load_data


def main():
    data, _, _ = load_data()
    owner = data.listings["host_id"].values
    owners = np.random.default_rng(42).permutation(np.unique(owner))

    rows = []
    for fold, group in enumerate(np.array_split(owners, 5), start=1):
        results, _ = evaluate(data, np.isin(owner, group), ["OLS", PLAIN_GMM, PREFERRED])
        rows += [{"fold": fold, **result} for result in results]

    columns = ["fold", "model", "R2", "coverage", "new_p_area", "new_p_features"]
    table = pd.DataFrame(rows)[columns]
    table.to_csv(os.path.join(config.RESULTS, "unseen_owners.csv"), index=False)
    print(table.round(3).to_string(index=False))

    by_model = table.groupby("model")
    print("\nAverages:")
    print(by_model[["R2", "coverage"]].mean().round(3).to_string())
    print("\nFolds (of 5) with no difference between areas:")
    print(by_model["new_p_area"].agg(lambda p: (p > 0.05).sum()).to_string())


if __name__ == "__main__":
    main()
