"""Extra checks on the reviews. Needs data/reviews.csv.gz and the tokenizer of step 2.

Output: long_reviews.csv (Section 4.5): does cutting long reviews matter?
        dropped_listings.csv (Section 3.1): who are the listings with too few scored reviews?
"""

import os

import pandas as pd

import config
from error_tests import koenker_p
from features import COLUMN, load_data, region_of, standard_score
from sample import count_reviews
from spatial_models import fit_preferred, price_standard_errors
from step2_score_reviews import MAX_TOKENS
from text_tools import clean_text, load_tokenizer


def count_tokens(scored):
    """Count the tokens of each scored review."""
    reviews = pd.read_csv(config.REVIEWS, usecols=["id", "comments"])
    reviews = reviews[reviews["id"].isin(scored["id"])]
    texts = [clean_text(text) for text in reviews["comments"]]

    tokenize = load_tokenizer()
    lengths = []
    for start in range(0, len(texts), 5000):
        lengths += [len(tokens) for tokens in tokenize(texts[start : start + 5000])]
    return pd.Series(lengths, index=reviews["id"].values)


def check_long_reviews(data, scored):
    """Compare the effect of sentiment with and without the reviews that were cut."""
    n_tokens = count_tokens(scored)
    print("Median length:", n_tokens.median(), "tokens")
    print("Share of reviews that were cut:", round((n_tokens > MAX_TOKENS).mean(), 3))

    uncut = scored[scored["id"].map(n_tokens).values <= MAX_TOKENS]
    by_listing = uncut.groupby("listing_id")["stars"].agg(["mean", "size"])
    ids = data.listings["id"]
    enough = (ids.map(by_listing["size"]).fillna(0) >= config.MIN_REVIEWS).values
    versions = {
        "all scored reviews": data.listings["text"],
        "only reviews that were not cut": ids.map(by_listing["mean"]),
    }

    rows = []
    for name, score in versions.items():
        X = data.X[enough].copy()
        X[:, COLUMN["sentiment"]] = standard_score(score[enough])
        model, W = fit_preferred(data.y[enough], X, data.xy[enough])
        se = price_standard_errors(model, X, W, data.squares[enough])
        rows.append(
            {
                "sentiment_from": name,
                "n": int(enough.sum()),
                "sentiment": model.b[COLUMN["sentiment"]],
                "se": se[COLUMN["sentiment"]],
                "coast": model.b[COLUMN["ln_coast"]],
                "se_coast": se[COLUMN["ln_coast"]],
                "p_area": koenker_p(model.balanced_errors, data.areas[enough]),
            }
        )
    return pd.DataFrame(rows)


def describe_dropped_listings():
    """Compare the listings dropped for having too few scored reviews with those kept."""
    listings = pd.read_csv(config.LISTINGS, low_memory=False)
    listings = listings.merge(pd.read_csv(config.DISTANCES), on="id")
    languages = pd.read_csv(config.LANGUAGES, keep_default_na=False)

    price = listings["price_quote_price_per_night"]
    region = region_of(listings["neighbourhood_cleansed"]).fillna("Rethymno")  # Amari
    n_greek = count_reviews(listings, languages, ["el"])
    n_scored = count_reviews(listings, languages, config.REVIEW_LANGUAGES)
    candidates = price.notna() & (listings["number_of_reviews"] >= config.MIN_REVIEWS)
    enough = n_scored >= config.MIN_REVIEWS

    def describe(group):
        reviews = listings["number_of_reviews"][group]
        summary = {
            "listings": group.sum(),
            "median km to the coast": listings["km"][group].median(),
            "median price": price[group].median(),
            "median reviews": reviews.median(),
            "% of reviews in Greek": 100 * n_greek[group].sum() / reviews.sum(),
        }
        for unit in config.REGIONS:
            summary[f"% in {unit}"] = 100 * (region[group] == unit).mean()
        return summary

    return pd.DataFrame(
        {"dropped": describe(candidates & ~enough), "kept": describe(candidates & enough)}
    )


def main():
    data, scored, _ = load_data()

    long_reviews = check_long_reviews(data, scored)
    long_reviews.to_csv(os.path.join(config.RESULTS, "long_reviews.csv"), index=False)
    print(long_reviews.round(3).to_string(index=False))

    dropped = describe_dropped_listings()
    dropped.to_csv(os.path.join(config.RESULTS, "dropped_listings.csv"))
    print("\nListings with too few scored reviews")
    print(dropped.round(2).to_string())


if __name__ == "__main__":
    main()
