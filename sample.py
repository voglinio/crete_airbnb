"""Choose the listings of the study (Section 3.1 of the paper)."""

import pandas as pd

import config


def count_reviews(listings, languages, codes):
    """Count the reviews of each listing that are written in the given languages."""
    counts = languages[languages["lang"].isin(codes)].groupby("listing_id").size()
    return listings["id"].map(counts).fillna(0)


def select_listings():
    """Apply the selection rules one after the other.

    Returns the listings that are kept and a table with the number left after each rule.
    """
    listings = pd.read_csv(config.LISTINGS, low_memory=False)
    languages = pd.read_csv(config.LANGUAGES, keep_default_na=False)

    listings["n_text"] = count_reviews(listings, languages, config.REVIEW_LANGUAGES)
    listings["price"] = listings["price_quote_price_per_night"]
    listings["checkin"] = pd.to_datetime(listings["price_quote_checkin_date"])
    checkout = pd.to_datetime(listings["price_quote_checkout_date"])
    listings["nights"] = (checkout - listings["checkin"]).dt.days

    size_columns = ["bedrooms", "beds", "bathrooms_text", "accommodates"]
    rules = {
        "Price quote": listings["price"].notna(),
        "At least 3 reviews": listings["number_of_reviews"] >= config.MIN_REVIEWS,
        "At least 3 reviews in the six languages": listings["n_text"] >= config.MIN_REVIEWS,
        "Complete size information": listings[size_columns].notna().all(axis=1),
        "No dormitory beds, long stays or extreme prices": (
            (listings["room_type"] != "Shared room")
            & (listings["nights"] <= config.MAX_NIGHTS)
            & (listings["price"] <= config.MAX_PRICE)
        ),
    }

    keep = pd.Series(True, index=listings.index)
    steps = [("All listings", len(listings))]
    for name, passes in rules.items():
        keep = keep & passes
        steps.append((name, int(keep.sum())))

    return listings[keep].reset_index(drop=True), pd.DataFrame(steps, columns=["step", "n"])
