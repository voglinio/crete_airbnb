"""Compare models on listings that they have not seen (Section 3.5 of the paper)."""

import numpy as np

import config
from error_tests import all_tests, morans_i
from features import standardise
from spatial_models import (
    LogDeterminant,
    add_neighbours_features,
    expected_sd_of_new,
    find_neighbours,
    fit_error_gmm,
    fit_lag_2sls,
    fit_lag_and_error_gmm,
    fit_ml,
    fit_ols,
    fit_with_variance,
    forecast_new,
    neighbour_weights,
    predict_each_from_others,
    r_squared,
)

PLAIN_GMM = "Spatial error, GMM"
GMM_FEATURES = "Spatial error, GMM + variance by features"
PREFERRED = "Spatial error, GMM + variance by features and place"

# The models that need maximum likelihood: name -> (spatial lag?, spatial error?)
ML_MODELS = {
    "Spatial lag, ML": (True, False),
    "Spatial error, ML": (False, True),
    "Lag and error, ML": (True, True),
    "Spatial Durbin, ML": (True, False),
    "Spatial Durbin error, ML": (False, True),
}

# The models that also use the average features of the neighbours
WITH_NEIGHBOURS_FEATURES = [
    "Spatially lagged features (SLX)",
    "Spatial Durbin, ML",
    "Spatial Durbin error, ML",
]

# The twelve models, in the order of Table 3
ALL_MODELS = [
    "OLS",
    "Spatially lagged features (SLX)",
    "Spatial lag, ML",
    "Spatial lag, 2SLS",
    "Spatial error, ML",
    PLAIN_GMM,
    "Lag and error, ML",
    "Lag and error, GMM",
    "Spatial Durbin, ML",
    "Spatial Durbin error, ML",
    GMM_FEATURES,
    PREFERRED,
]


def random_split(n, seed):
    """Choose 20% of the listings at random. Returns True for these 'new' listings."""
    order = np.random.default_rng(seed).permutation(n)
    new = order[: int(config.SHARE_OF_NEW_LISTINGS * n)]
    return np.isin(np.arange(n), new)


def fit_model(name, y, X, Z, W, xy, log_determinant):
    """Fit one of the twelve models by its name."""
    if name in ("OLS", "Spatially lagged features (SLX)"):
        return fit_ols(y, X)
    if name in ML_MODELS:
        lag, error = ML_MODELS[name]
        return fit_ml(y, X, W, log_determinant, lag, error)
    if name == "Spatial lag, 2SLS":
        return fit_lag_2sls(y, X, W)
    if name == "Lag and error, GMM":
        return fit_lag_and_error_gmm(y, X, W)
    if name == PLAIN_GMM:
        return fit_error_gmm(y, X, W)
    if name == GMM_FEATURES:
        return fit_with_variance(y, X, Z, W)
    if name == PREFERRED:
        _, neighbours = find_neighbours(xy)
        return fit_with_variance(y, X, Z, W, neighbours)
    raise ValueError(f"Unknown model: {name}")


def evaluate(data, is_new, model_names, X=None):
    """Fit the models on the known listings and check them on the new ones.

    X: the table of the price equation, if it is not the usual twelve features.

    Returns
      results:   one row per model, with R2 and the tests. Columns with est_ refer to
                 the listings used in the model, columns with new_ to the new listings.
      forecasts: for each model, the errors on new listings and their expected size.
    """
    known = ~is_new
    y = data.y
    y_known = y[known]
    Z = standardise(data.X, rows=known)
    X = Z if X is None else X

    W_all = neighbour_weights(data.xy)
    W_known = neighbour_weights(data.xy[known])
    W_new = neighbour_weights(data.xy[is_new])
    needs_ml = any(name in ML_MODELS for name in model_names)
    log_determinant = LogDeterminant(W_known) if needs_ml else None

    results = []
    forecasts = {}
    for name in model_names:
        # 1. Fit the model on the known listings
        X_known, X_all = X[known], X
        if name in WITH_NEIGHBOURS_FEATURES:
            X_known = add_neighbours_features(W_known, X_known)
            X_all = add_neighbours_features(W_all, X_all)
        model = fit_model(
            name, y_known, X_known, Z[known], W_known, data.xy[known], log_determinant
        )

        # 2. Expected size of the error of every listing
        sd = np.empty(len(y))
        if model.variance is None:
            sd[known] = model.errors.std()
        else:
            sd[known] = model.variance.expected_sd()
        sd[is_new] = expected_sd_of_new(
            model, Z[is_new], Z[known], data.xy[is_new], data.xy[known]
        )

        # 3. Forecast the new listings
        forecast, forecast_sd = forecast_new(y, X_all, W_all, model, sd, is_new)
        new_errors = y[is_new] - forecast
        relative_errors = new_errors / forecast_sd
        forecasts[name] = (new_errors, forecast_sd)

        # 4. Test the errors
        tests_known = all_tests(
            model.balanced_errors, Z[known], X_known @ model.b, data.areas[known], W_known
        )
        tests_new = all_tests(
            relative_errors, Z[is_new], (X_all @ model.b)[is_new], data.areas[is_new], W_new
        )

        fitted = predict_each_from_others(y_known, X_known, model, W_known)
        row = {
            "model": name,
            "rho": model.rho,
            "lam": model.lam,
            "theta": model.variance.coefficients[-1] if name == PREFERRED else np.nan,
            "R2_est": r_squared(y_known, fitted),
            "R2": r_squared(y[is_new], forecast),
            "moran": morans_i(model.balanced_errors, W_known),
            "coverage": share_inside_range(relative_errors),
        }
        row.update({"est_" + test: value for test, value in tests_known.items()})
        row.update({"new_" + test: value for test, value in tests_new.items()})
        results.append(row)
    return results, forecasts


def share_inside_range(relative_errors):
    """Share of the prices inside the 95% range of the model."""
    return (np.abs(relative_errors) <= 1.96).mean()
