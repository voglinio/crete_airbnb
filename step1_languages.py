"""Step 1. Find the language of every review.

Input:  data/reviews.csv.gz
Output: data/review_languages.csv.gz (listing_id, id, lang)
"""

import re
from multiprocessing import Pool

import pandas as pd
import py3langid

import config
from text_tools import clean_text

HAS_A_LETTER = re.compile(r"[^\W\d_]")


def find_language(text):
    """Return a two-letter language code, or an empty text if there is nothing to read."""
    text = clean_text(text)
    if len(text) < 3 or not HAS_A_LETTER.search(text):
        return ""
    # The first 600 characters are enough to recognise a language.
    return py3langid.classify(text[:600])[0]


def main():
    reviews = pd.read_csv(config.REVIEWS, usecols=["listing_id", "id", "comments"])
    reviews["comments"] = reviews["comments"].fillna("")

    # Use all the processor cores.
    with Pool() as pool:
        reviews["lang"] = pool.map(find_language, reviews["comments"].tolist(), chunksize=2000)

    reviews[["listing_id", "id", "lang"]].to_csv(config.LANGUAGES, index=False)
    print("Most common languages:")
    print(reviews["lang"].value_counts().head(12))


if __name__ == "__main__":
    main()
