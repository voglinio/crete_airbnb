"""Tests of the errors (Section 3.5 of the paper).

A p-value above 0.05 means that the test finds no problem.
"""

import numpy as np
from scipy import stats


def koenker_p(errors, columns):
    """Koenker's test: does the size of the errors depend on these columns?"""
    n = len(errors)
    squared = errors**2
    columns = columns[:, columns.std(axis=0) > 0]  # a constant column says nothing

    # How much of the squared errors do the columns explain?
    table = np.column_stack([np.ones(n), columns])
    Q, R = np.linalg.qr(table)
    size = np.abs(np.diag(R))
    Q = Q[:, size > 1e-9 * size.max()]  # drop repeated columns
    explained = Q @ (Q.T @ squared)
    share = ((explained - squared.mean()) ** 2).sum() / ((squared - squared.mean()) ** 2).sum()
    return stats.chi2.sf(n * share, Q.shape[1] - 1)


def white_p(errors, predicted):
    """White's test, short form: does the size of the errors depend on the predicted price?"""
    f = (predicted - predicted.mean()) / predicted.std()
    return koenker_p(errors, np.column_stack([f, f**2]))


def morans_i(values, W):
    """Moran's I: are neighbours alike? Zero means no pattern."""
    v = values - values.mean()
    return (v @ (W @ v)) / (v @ v)


def clustering_test(errors, W, shuffles=499):
    """Are large errors close to other large errors?

    Returns Moran's I of the squared errors and its p-value. The p-value compares it
    with 499 random shuffles of the same values.
    """
    v = errors**2 - (errors**2).mean()
    observed = morans_i(v, W)
    random = np.random.default_rng(1)
    shuffled = []
    for _ in range(shuffles):
        p = random.permutation(v)
        shuffled.append(p @ (W @ p) / (v @ v))
    p_value = (1 + np.sum(np.array(shuffled) >= observed)) / (shuffles + 1)
    return observed, p_value


def all_tests(errors, features, predicted, areas, W):
    """Run the four tests. `features` has the constant in its first column."""
    clustering, clustering_p = clustering_test(errors, W)
    return {
        "p_features": koenker_p(errors, features[:, 1:]),
        "p_White": white_p(errors, predicted),
        "p_area": koenker_p(errors, areas),
        "I_e2": clustering,
        "p_e2": clustering_p,
    }


def lagrange_multiplier_tests(y, X, W, b, errors):
    """Lag or error? Tests of Anselin et al. (1996) on the errors of OLS."""
    variance = errors @ errors / len(errors)
    trace = (W.T @ W).diagonal().sum() + W.multiply(W.T).sum()
    WXb = W @ (X @ b)
    unexplained = WXb - X @ np.linalg.lstsq(X, WXb, rcond=None)[0]
    J = (unexplained @ unexplained) / variance + trace

    lag = errors @ (W @ y) / variance
    error = errors @ (W @ errors) / variance
    return {
        "lag": lag**2 / J,
        "error": error**2 / trace,
        "robust lag": (lag - error) ** 2 / (J - trace),
        "robust error": (error - trace / J * lag) ** 2 / (trace * (1 - trace / J)),
    }
