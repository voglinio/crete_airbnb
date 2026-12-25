"""Step 2. Give each review 1 to 5 stars from its text alone.

Model:  nlptown/bert-base-multilingual-uncased-sentiment
        (the 8-bit version by Xenova, which runs on a normal processor)
Input:  data/reviews.csv.gz, data/review_languages.csv.gz
Output: data/review_stars.csv.gz (listing_id, id, lang, p1 ... p5)
        p1 ... p5 are the probabilities of 1 ... 5 stars

This step takes about three hours on two processor cores (about 50 reviews a second).
It saves as it goes: if it stops, start it again and it continues.

For a quick test with the first 300 reviews:  python step2_score_reviews.py 300
"""

import os
import sys
import time
import urllib.request

import numpy as np
import onnxruntime
import pandas as pd

import config
from sample import select_listings
from text_tools import clean_text, load_tokenizer

DOWNLOAD_FROM = (
    "https://huggingface.co/Xenova/bert-base-multilingual-uncased-sentiment/resolve/main/"
)
MODEL_FILES = ["tokenizer.json", "onnx/model_quantized.onnx"]

MAX_TOKENS = 128  # longer reviews are cut
BATCH_SIZE = 64  # reviews read together by the model
SAVE_EVERY = 6400  # reviews between two saves

PROBABILITIES = ["p1", "p2", "p3", "p4", "p5"]
COLUMNS = ["listing_id", "id", "lang"] + PROBABILITIES


def download_model():
    """Download the model files that are not there yet."""
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    for name in MODEL_FILES:
        target = os.path.join(config.MODEL_DIR, os.path.basename(name))
        if not os.path.exists(target):
            print("downloading", name)
            urllib.request.urlretrieve(DOWNLOAD_FROM + name, target + ".part")
            os.replace(target + ".part", target)


def cut(tokens):
    """Shorten a long review, but keep its last token, which marks the end of the text."""
    if len(tokens) <= MAX_TOKENS:
        return tokens
    return tokens[: MAX_TOKENS - 1] + tokens[-1:]


def score_reviews(texts, tokenize, model):
    """Return a table with one row per review and the probability of each star."""
    tokens = [cut(t) for t in tokenize([clean_text(text) for text in texts])]
    lengths = np.array([len(t) for t in tokens])
    probabilities = np.zeros((len(tokens), 5), np.float32)

    # Reviews of similar length go together, so that little space is wasted.
    by_length = np.argsort(lengths, kind="stable")
    for start in range(0, len(tokens), BATCH_SIZE):
        batch = by_length[start : start + BATCH_SIZE]

        ids = np.zeros((len(batch), lengths[batch].max()), np.int64)
        mask = np.zeros_like(ids)  # 1 = a real token, 0 = empty space
        for row, review in enumerate(batch):
            ids[row, : lengths[review]] = tokens[review]
            mask[row, : lengths[review]] = 1

        inputs = {
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(ids),
        }
        output = model.run(None, inputs)[0]

        # Turn the output of the model into probabilities that add up to one (softmax).
        output = np.exp(output - output.max(axis=1, keepdims=True))
        probabilities[batch] = output / output.sum(axis=1, keepdims=True)

    return probabilities


def load_reviews_to_score():
    """Load the reviews of the selected listings in the six languages."""
    listings, _ = select_listings()
    languages = pd.read_csv(config.LANGUAGES, keep_default_na=False).set_index("id")["lang"]

    reviews = pd.read_csv(config.REVIEWS, usecols=["listing_id", "id", "comments"])
    reviews["lang"] = languages.reindex(reviews["id"]).values
    in_sample = reviews["listing_id"].isin(listings["id"])
    readable = reviews["lang"].isin(config.REVIEW_LANGUAGES)
    return reviews[in_sample & readable]


def main():
    test_size = int(sys.argv[1]) if len(sys.argv) > 1 else None

    download_model()
    tokenize = load_tokenizer()
    model = onnxruntime.InferenceSession(
        os.path.join(config.MODEL_DIR, "model_quantized.onnx"),
        providers=["CPUExecutionProvider"],
    )

    reviews = load_reviews_to_score()
    unfinished_file = config.STARS + ".part.csv"
    if test_size:
        reviews = reviews.head(test_size)
        unfinished_file = config.STARS + ".test.csv"

    # Skip the reviews that an earlier run has already scored.
    if not os.path.exists(unfinished_file):
        pd.DataFrame(columns=COLUMNS).to_csv(unfinished_file, index=False)
    done = pd.read_csv(unfinished_file, usecols=["id"])["id"]
    reviews = reviews[~reviews["id"].isin(done)]
    print("reviews to score:", len(reviews), flush=True)

    start_time = time.time()
    for start in range(0, len(reviews), SAVE_EVERY):
        part = reviews.iloc[start : start + SAVE_EVERY].copy()
        part[PROBABILITIES] = score_reviews(part["comments"], tokenize, model)
        part[COLUMNS].round(5).to_csv(unfinished_file, mode="a", header=False, index=False)
        print(start + len(part), "done after", round(time.time() - start_time), "s", flush=True)

    if not test_size:
        pd.read_csv(unfinished_file).to_csv(config.STARS, index=False)
        os.remove(unfinished_file)


if __name__ == "__main__":
    main()
