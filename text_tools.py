"""Small tools for the text of the reviews, used by several steps."""

import html
import os
import re

from tokenizers import Tokenizer

import config

HTML_TAG = re.compile(r"<[^>]+>|\r")


def clean_text(text):
    """Remove HTML tags and codes from a review."""
    return html.unescape(HTML_TAG.sub(" ", str(text))).strip()


def load_tokenizer():
    """Return a function that turns a list of texts into lists of token numbers."""
    tokenizer = Tokenizer.from_file(os.path.join(config.MODEL_DIR, "tokenizer.json"))

    # The library changed in version 1.0, so both versions are supported.
    if hasattr(tokenizer, "compile"):
        compiled = tokenizer.compile()

        def tokenize(texts):
            encoded = compiled.encode_batch(texts, padding=None, truncation=None)
            return [list(item.ids) for item in encoded]

    else:
        tokenizer.no_padding()
        tokenizer.no_truncation()

        def tokenize(texts):
            return [list(item.ids) for item in tokenizer.encode_batch(texts)]

    return tokenize
