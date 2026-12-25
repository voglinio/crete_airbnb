"""The spatial models (Sections 3.3 and 3.4 of the paper).

All the models are special cases of:

    y = rho * W y + X b + u        rho: neighbours' prices matter   (spatial lag)
    u = lam * W u + e              lam: neighbours' errors matter   (spatial error)

W holds the weights of the neighbours. In the preferred model the size of the
remaining error e also differs between listings: see fit_with_variance().
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sparse
from scipy import optimize
from scipy.interpolate import BarycentricInterpolator
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from spreg.error_sp_het import BaseGM_Endog_Error_Het, BaseGM_Error_Het

import config
from features import standardise


# ----------------------------------------------------------------------
# What a fitted model holds
# ----------------------------------------------------------------------
@dataclass
class VarianceEquation:
    """Equation (3): ln(error variance) = Z * coefficients (+ theta * h)."""

    coefficients: np.ndarray  # constant, features and, last, theta (if h is used)
    table: np.ndarray  # the columns of the equation: features (and h)
    feature_coefficients: np.ndarray  # used inside h (the ones with a tilde in the paper)
    uses_neighbours: bool
    mean_of_h: float

    def expected_sd(self):
        """Expected size of the error of each listing used in the model."""
        return np.exp(self.table @ self.coefficients / 2)


@dataclass
class Model:
    """A fitted price model."""

    b: np.ndarray  # coefficients of the price equation
    rho: float  # spatial lag
    lam: float  # spatial error
    errors: np.ndarray  # the remaining errors e
    scale: np.ndarray  # relative size of each error (all ones without equation 3)
    lam_se: float = np.nan
    variance: VarianceEquation = None

    @property
    def balanced_errors(self):
        """Equation (4): errors divided by their relative size."""
        return self.errors / self.scale


# ----------------------------------------------------------------------
# Neighbours
# ----------------------------------------------------------------------
def shift_slightly(xy):
    """Move each point by up to half a metre, because some listings share one address."""
    return xy + np.random.default_rng(0).uniform(-0.5, 0.5, xy.shape)


def find_neighbours(xy, k=config.N_NEIGHBOURS):
    """Find the k nearest listings of each listing. Returns distances and row numbers."""
    points = shift_slightly(xy)
    distance, neighbour = cKDTree(points).query(points, k + 1)
    return distance[:, 1:], neighbour[:, 1:]  # the first one is the listing itself


def find_neighbours_of_new(xy_new, xy_known, k=config.N_NEIGHBOURS):
    """Find the k nearest known listings of each new listing."""
    return cKDTree(shift_slightly(xy_known)).query(xy_new, k)[1]


def neighbour_weights(xy, k=config.N_NEIGHBOURS):
    """Build W: closer neighbours count more, and the weights of a listing add up to one."""
    n = len(xy)
    distance, neighbour = find_neighbours(xy, k)
    weight = 1 / (distance + 50)  # 50 metres are added so that no weight explodes
    weight = weight / weight.sum(axis=1, keepdims=True)
    rows = np.repeat(np.arange(n), k)
    return sparse.csr_matrix((weight.ravel(), (rows, neighbour.ravel())), (n, n))


def add_neighbours_features(W, X):
    """Add the average features of the neighbours to the table."""
    return np.column_stack([X, W @ X[:, 1:]])


# ----------------------------------------------------------------------
# Maximum likelihood (ML)
# ----------------------------------------------------------------------
class LogDeterminant:
    """Fast approximation of ln|I - a W|, which every ML model needs many times.

    The exact value is computed at 22 points and interpolated between them.
    """

    LOWEST, HIGHEST, POINTS = -0.5, 0.97, 22

    def __init__(self, W):
        identity = sparse.identity(W.shape[0], format="csc")
        middle = (self.LOWEST + self.HIGHEST) / 2
        half_width = (self.HIGHEST - self.LOWEST) / 2
        angles = (2 * np.arange(self.POINTS) + 1) * np.pi / (2 * self.POINTS)
        points = middle + half_width * np.cos(angles)

        values = []
        for a in points:
            factors = splu((identity - a * W).tocsc(), permc_spec="COLAMD")
            values.append(np.log(np.abs(factors.U.diagonal())).sum())
        self.interpolate = BarycentricInterpolator(points, values)
        self.limits = (self.LOWEST + 0.005, self.HIGHEST - 0.005)

    def __call__(self, a):
        return float(self.interpolate(a))


def least_squares(y, X):
    """Return the coefficients and errors of ordinary least squares."""
    b = np.linalg.solve(X.T @ X, X.T @ y)
    return b, y - X @ b


def fit_ols(y, X):
    b, errors = least_squares(y, X)
    return Model(b=b, rho=0.0, lam=0.0, errors=errors, scale=np.ones(len(y)))


def fit_ml(y, X, W, log_determinant, lag, error):
    """Fit a model with a spatial lag, a spatial error, or both."""
    n = len(y)
    Wy, WX = W @ y, W @ X
    WWy = W @ Wy

    def split_parameters(parameters):
        rho = parameters[0] if lag else 0.0
        lam = parameters[-1] if error else 0.0
        return rho, lam

    def solve(parameters):
        """Remove the spatial part and fit the rest by least squares."""
        rho, lam = split_parameters(parameters)
        y_filtered = y - rho * Wy - lam * (Wy - rho * WWy)
        X_filtered = X - lam * WX
        return least_squares(y_filtered, X_filtered)

    def minus_log_likelihood(parameters):
        rho, lam = split_parameters(parameters)
        _, errors = solve(parameters)
        value = -n / 2 * (np.log(2 * np.pi * (errors @ errors) / n) + 1)
        if lag:
            value += log_determinant(rho)
        if error:
            value += log_determinant(lam)
        return -value

    # With two parameters the search starts from two places, to avoid a poor local solution.
    if lag and error:
        starts = [np.array([0.1, 0.3]), np.array([0.4, -0.1])]
    else:
        starts = [np.array([0.3])]
    limits = [log_determinant.limits] * len(starts[0])
    searches = [
        optimize.minimize(minus_log_likelihood, start, bounds=limits, method="L-BFGS-B")
        for start in starts
    ]
    best = min(searches, key=lambda search: search.fun).x

    rho, lam = split_parameters(best)
    b, errors = solve(best)
    return Model(b=b, rho=rho, lam=lam, errors=errors, scale=np.ones(n))


# ----------------------------------------------------------------------
# Two-stage least squares (2SLS) for the spatial lag
# ----------------------------------------------------------------------
def fit_lag_2sls(y, X, W):
    """Spatial lag model. The neighbours' features stand in for the neighbours' prices."""
    WX = W @ X[:, 1:]
    instruments = np.column_stack([X, WX, W @ WX])
    instruments = instruments / np.sqrt((instruments**2).sum(axis=0))
    Q = np.linalg.qr(instruments)[0]

    table = np.column_stack([X, W @ y])
    table_predicted = Q @ (Q.T @ table)
    solution = np.linalg.solve(table_predicted.T @ table, table_predicted.T @ y)
    return Model(
        b=solution[:-1],
        rho=solution[-1],
        lam=0.0,
        errors=y - table @ solution,
        scale=np.ones(len(y)),
    )


# ----------------------------------------------------------------------
# Generalised method of moments (GMM), Kelejian and Prucha (2010)
# ----------------------------------------------------------------------
def fit_error_gmm(y, X, W, scale=None):
    """Equations (1) and (2): spatial error model that allows unequal variances.

    If the relative size of the errors is given (scale), the data are divided by it
    first: this is equation (4). The result is again a spatial error model.
    """
    if scale is None:
        scale = np.ones(len(y))
    W_scaled = (sparse.diags(1 / scale) @ W @ sparse.diags(scale)).tocsr()
    fit = BaseGM_Error_Het(
        (y / scale)[:, None], X / scale[:, None], W_scaled, max_iter=1, step1c=True
    )

    b = fit.betas[:-1, 0]
    lam = float(fit.betas[-1, 0])
    u = y - X @ b  # what the features leave unexplained
    return Model(
        b=b,
        rho=0.0,
        lam=lam,
        errors=u - lam * (W @ u),
        scale=scale,
        lam_se=np.sqrt(fit.vm[-1, -1]),
    )


def fit_lag_and_error_gmm(y, X, W):
    """Model with both a spatial lag and a spatial error."""
    Wy = W @ y
    WX = W @ X[:, 1:]
    instruments = np.column_stack([WX, W @ WX])
    fit = BaseGM_Endog_Error_Het(
        y[:, None], X, Wy[:, None], instruments, W, max_iter=1, step1c=True
    )

    *b, rho, lam = fit.betas[:, 0]
    b = np.array(b)
    u = y - X @ b - rho * Wy
    return Model(b=b, rho=rho, lam=lam, errors=u - lam * (W @ u), scale=np.ones(len(y)))


# ----------------------------------------------------------------------
# The variance equation
# ----------------------------------------------------------------------
def fit_variance_equation(errors, Z):
    """Explain the size of the errors: ln(variance) = Z * g, following Harvey (1976).

    The coefficients are improved step by step until they stop changing.
    """
    squared = errors**2
    g = np.zeros(Z.shape[1])
    g[0] = np.log(squared.mean())  # start: the same variance for all
    projection = np.linalg.pinv(Z)
    for _ in range(60):
        expected = np.exp(Z @ g)
        change = projection @ (squared / expected - 1)
        # Very large steps are shortened, to keep the search stable.
        largest = max(1e-12, np.abs(Z @ change).max())
        change = change * min(1, 1.5 / largest)
        g = g + change
        if np.abs(change).max() < 1e-8:
            break
    return g


def neighbours_error_size(errors, Z, feature_coefficients, neighbours):
    """Equation (5), before centring: ln(mean squared error of the ten neighbours).

    Each squared error is first divided by the variance that the neighbour's own
    features predict.
    """
    adjusted = errors**2 / np.exp(Z @ feature_coefficients)
    return np.log(adjusted[neighbours].mean(axis=1))


def fit_with_variance(y, X, Z, W, neighbours=None):
    """The GMM model with an explained variance: equations (1) to (5).

    Z:          the features of the variance equation (standardised)
    neighbours: the ten nearest listings of each listing. Without them, the variance
                depends on the features only.

    Prices and variances are fitted in turns, until no error size changes by more
    than 0.1%.
    """
    n_features = Z.shape[1]
    model = fit_error_gmm(y, X, W)
    feature_coefficients = np.zeros(n_features)
    mean_of_h = 0.0

    for round_number in range(30):
        # 1. The columns of the variance equation: the features and, if asked, h
        table = Z
        if neighbours is not None:
            h = neighbours_error_size(model.errors, Z, feature_coefficients, neighbours)
            mean_of_h = h.mean()
            table = np.column_stack([Z, h - mean_of_h])

        # 2. Fit the variance equation
        g = fit_variance_equation(model.errors, table)
        if neighbours is not None and round_number > 0:
            # Averaging with the previous round keeps the steps stable.
            feature_coefficients = 0.5 * g[:n_features] + 0.5 * feature_coefficients
        else:
            feature_coefficients = g[:n_features]

        # 3. Relative size of each error (typical size = 1)
        scale = np.exp(table @ g / 2)
        scale = scale / np.exp(np.log(scale).mean())

        # 4. Fit the price model again with balanced errors
        largest_change = np.abs(np.log(scale / model.scale)).max()
        model = fit_error_gmm(y, X, W, scale)
        if largest_change < 0.001:
            break

    model.variance = VarianceEquation(
        coefficients=g,
        table=table,
        feature_coefficients=feature_coefficients,
        uses_neighbours=neighbours is not None,
        mean_of_h=mean_of_h,
    )
    return model


def fit_preferred(y, X, xy, k=config.N_NEIGHBOURS):
    """Fit the preferred model of the paper. Returns the model and its weights W."""
    W = neighbour_weights(xy, k)
    _, neighbours = find_neighbours(xy, k)
    return fit_with_variance(y, X, standardise(X), W, neighbours), W


# ----------------------------------------------------------------------
# Standard errors
# ----------------------------------------------------------------------
def clustered_se(table, scores, groups):
    """Standard errors that allow the errors within a group to be related."""
    inverse = np.linalg.inv(table.T @ table)
    group_sums = pd.DataFrame(scores).groupby(groups).sum().values
    n_groups = len(group_sums)
    covariance = inverse @ (group_sums.T @ group_sums) @ inverse
    return np.sqrt(np.diag(covariance) * n_groups / (n_groups - 1))


def price_standard_errors(model, X, W, squares):
    """Standard errors of the price equation, clustered in 10 x 10 km squares."""
    table = (X - model.lam * (W @ X)) / model.scale[:, None]
    return clustered_se(table, table * model.balanced_errors[:, None], squares)


def variance_standard_errors(model, squares):
    """Standard errors of the variance equation, clustered in the same way."""
    table = model.variance.table
    surprise = (model.errors / model.variance.expected_sd()) ** 2 - 1
    return clustered_se(table, table * surprise[:, None], squares)


# ----------------------------------------------------------------------
# Forecasts
# ----------------------------------------------------------------------
def r_squared(y, predicted):
    return 1 - ((y - predicted) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def expected_price(feature_part, W, rho):
    """Expected ln price before looking at the neighbours' errors."""
    if rho == 0:
        return feature_part
    identity = sparse.identity(len(feature_part), format="csc")
    return splu((identity - rho * W).tocsc()).solve(feature_part)


def precision_matrix(W, rho, lam, sd):
    """The inverse of the covariance between the prices of all the listings."""
    identity = sparse.identity(W.shape[0], format="csr")
    M = sparse.diags(1 / sd) @ (identity - lam * W) @ (identity - rho * W)
    return (M.T @ M).tocsc()


def predict_each_from_others(y, X, model, W):
    """Predict each listing from its features and the prices of all the others."""
    expected = expected_price(X @ model.b, W, model.rho)
    if model.rho == 0 and model.lam == 0:
        return expected
    Q = precision_matrix(W, model.rho, model.lam, model.scale)
    return y - (Q @ (y - expected)) / Q.diagonal()


def expected_sd_of_new(model, Z_new, Z_known, xy_new, xy_known):
    """Expected size of the error of listings that the model has not seen."""
    variance = model.variance
    if variance is None:  # the same for all
        return np.full(len(Z_new), model.errors.std())
    table = Z_new
    if variance.uses_neighbours:
        neighbours = find_neighbours_of_new(xy_new, xy_known)
        h = neighbours_error_size(
            model.errors, Z_known, variance.feature_coefficients, neighbours
        )
        table = np.column_stack([Z_new, h - variance.mean_of_h])
    return np.exp(table @ variance.coefficients / 2)


def forecast_new(y, X, W, model, sd, is_new):
    """Forecast new listings from their features and the prices of the known listings.

    y, X, W and sd cover all the listings, but the prices of new ones are not used.
    Returns the forecast of ln price and its standard deviation.
    """
    if model.rho == 0 and model.lam == 0:
        return X[is_new] @ model.b, sd[is_new]

    known = ~is_new
    expected = expected_price(X @ model.b, W, model.rho)
    Q = precision_matrix(W, model.rho, model.lam, sd)[is_new]
    covariance = np.linalg.inv(Q[:, is_new].toarray())
    correction = covariance @ (Q[:, known] @ (y[known] - expected[known]))
    return expected[is_new] - correction, np.sqrt(np.diag(covariance))
