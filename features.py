"""Build the price, the twelve features and the locations (Section 3.2 of the paper)."""

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from sample import select_listings

FEATURES = [
    "sentiment",
    "ln_coast",
    "ln_reviews",
    "ln_amenities",
    "ln_capacity",
    "ln_bedrooms",
    "ln_bathrooms",
    "private_pool",
    "sea_view",
    "villa",
    "entire_home",
    "superhost",
]

# Column of each feature in the table X. Column 0 is the constant.
COLUMN = {name: number for number, name in enumerate(FEATURES, start=1)}


@dataclass
class Data:
    """Everything that the models need, with one row per listing."""

    listings: pd.DataFrame  # all the columns, including the features
    y: np.ndarray  # logarithm of the nightly price
    X: np.ndarray  # constant and twelve features
    xy: np.ndarray  # position on the map in metres
    areas: np.ndarray  # one 0/1 column per municipality (the first one is left out)
    squares: np.ndarray  # 10 x 10 km square of each listing, for the standard errors

    def __len__(self):
        return len(self.y)


def standard_score(values):
    """Rescale to mean 0 and standard deviation 1."""
    return (values - values.mean()) / values.std()


def table_with_constant(listings, columns):
    """Put a column of ones in front of the chosen columns."""
    return np.column_stack([np.ones(len(listings)), listings[columns].values.astype(float)])


def standardise(X, rows=None):
    """Rescale all the columns except the constant.

    The means and standard deviations come from the given rows only, so that new
    listings never influence the model.
    """
    reference = X if rows is None else X[rows]
    Z = X.copy()
    Z[:, 1:] = (X[:, 1:] - reference[:, 1:].mean(axis=0)) / reference[:, 1:].std(axis=0)
    return Z


# ----------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------
def load_review_scores(listings):
    """Load the scored reviews of the selected listings, with their expected stars."""
    reviews = pd.read_csv(config.STARS)
    reviews = reviews[reviews["listing_id"].isin(listings["id"])].copy()

    # Expected stars = 1 x p1 + 2 x p2 + ... + 5 x p5
    probabilities = reviews[["p1", "p2", "p3", "p4", "p5"]].values
    reviews["stars"] = probabilities @ np.arange(1, 6)

    # Stars compared with the average review in the same language (robustness check)
    language_mean = reviews.groupby("lang")["stars"].transform("mean")
    reviews["stars_centred"] = reviews["stars"] - language_mean
    return reviews


def add_review_features(listings, reviews):
    """Average the review scores of each listing."""
    english = reviews[reviews["lang"] == "en"].groupby("listing_id")["stars"]
    scores = reviews.groupby("listing_id").agg(
        text=("stars", "mean"), text_centred=("stars_centred", "mean")
    )
    scores["text_english"] = english.mean()
    scores["n_english"] = english.size()

    listings = listings.merge(scores, left_on="id", right_index=True, how="left")
    listings["n_english"] = listings["n_english"].fillna(0)
    listings["sentiment"] = standard_score(listings["text"])
    return listings


def count_bathrooms(text):
    """Read the number from texts such as '1.5 baths'. 'Half-bath' has no number: 0.5."""
    number = text.str.extract(r"([\d.]+)")[0].astype(float)
    number = number.where(~text.str.contains("alf-bath"), 0.5)
    return number.fillna(number.median())


def add_listing_features(listings):
    """Add size, type, comfort, activity and distance to the coast."""
    amenities = listings["amenities"].map(lambda text: {a.lower() for a in json.loads(text)})

    def has_amenity(pattern):
        return amenities.map(lambda names: any(re.search(pattern, a) for a in names)).astype(
            float
        )

    listings["n_amenities"] = amenities.map(len).clip(lower=1)
    listings["n_bathrooms"] = count_bathrooms(listings["bathrooms_text"])

    # Counts enter in logarithms. "1 +" is used where zero is possible.
    listings["ln_coast"] = np.log1p(listings["km"])
    listings["ln_reviews"] = np.log(listings["number_of_reviews"])
    listings["ln_amenities"] = np.log(listings["n_amenities"])
    listings["ln_capacity"] = np.log(listings["accommodates"])
    listings["ln_bedrooms"] = np.log1p(listings["bedrooms"])
    listings["ln_bathrooms"] = np.log1p(listings["n_bathrooms"])

    # Yes/no features: 1 or 0
    listings["private_pool"] = has_amenity(r"private.*pool|pool.*private")
    listings["sea_view"] = has_amenity(r"^(sea|ocean|beach|bay) view")
    is_villa = listings["property_type"].str.lower().str.contains("villa")
    listings["villa"] = is_villa.astype(float)
    listings["entire_home"] = (listings["room_type"] == "Entire home/apt").astype(float)
    listings["superhost"] = (listings["host_is_superhost"] == "t").astype(float)
    return listings


# ----------------------------------------------------------------------
# Areas
# ----------------------------------------------------------------------
def add_area(listings):
    """Use the municipality as area, with the smallest ones merged into one group."""
    municipality = listings["neighbourhood_cleansed"]
    size = municipality.map(municipality.value_counts())
    listings["area"] = municipality.where(size >= config.MIN_AREA_SIZE, "other")
    return listings


def region_of(municipality):
    """Return the regional unit of each municipality (empty for Amari)."""
    region = {name: unit for unit, names in config.REGIONS.items() for name in names}
    return municipality.map(region)


def ten_km_square(xy):
    """Name the 10 x 10 km square of each listing."""
    column, row = np.floor(xy / 10_000).astype(int).T
    return np.array([f"{c}_{r}" for c, r in zip(column, row)])


# ----------------------------------------------------------------------
# All together
# ----------------------------------------------------------------------
def load_data():
    """Return the data of the study, the scored reviews and the steps of the selection."""
    listings, selection_steps = select_listings()
    listings = listings.merge(pd.read_csv(config.DISTANCES), on="id")
    reviews = load_review_scores(listings)

    listings = add_review_features(listings, reviews)
    listings = add_listing_features(listings)
    listings = add_area(listings)

    xy = listings[["x", "y"]].values
    data = Data(
        listings=listings,
        y=np.log(listings["price"].values),
        X=table_with_constant(listings, FEATURES),
        xy=xy,
        areas=pd.get_dummies(listings["area"]).astype(float).values[:, 1:],
        squares=ten_km_square(xy),
    )
    return data, reviews, selection_steps
