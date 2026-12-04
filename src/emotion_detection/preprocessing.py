"""Deterministic text cleaning, shared by training, evaluation and the Streamlit app.

The same function must be applied to every split and to every message typed by a user.
"""

import re

# Auxiliary verbs whose "n't" contraction appears split as "<stem> t" in the data
# (for example "don t"). They are merged into one word ("dont") so that the
# negation stays in a single token.
NEGATION_STEMS = (
    "don", "didn", "doesn", "isn", "wasn", "aren", "weren", "couldn",
    "wouldn", "shouldn", "haven", "hasn", "hadn", "ain", "can", "won",
)

_APOSTROPHES = re.compile("['\u2019`]")
_NOT_LETTERS = re.compile(r"[^a-z\s]")
_A_BEFORE_HREF = re.compile(r"\ba\s+(?=href\b)")
_MARKUP_WORDS = re.compile(r"\b(?:https?|href|www|src|img)\b")
_SPLIT_NEGATION = re.compile(r"\b(" + "|".join(NEGATION_STEMS) + r")\s+t\b")
_SPACES = re.compile(r"\s+")


def clean_text(text):
    """Return the cleaned version of one message.

    Steps: lowercase; remove apostrophes ("don't" -> "dont"); replace every other
    character that is not a letter or a space; remove link and HTML leftovers
    (http, https, href, www, src, img, and the "a" before href); merge split
    negations ("don t" -> "dont"); collapse spaces. Negation words are kept.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    text = text.lower()
    text = _APOSTROPHES.sub("", text)
    text = _NOT_LETTERS.sub(" ", text)
    text = _A_BEFORE_HREF.sub("", text)
    text = _MARKUP_WORDS.sub(" ", text)
    text = _SPLIT_NEGATION.sub(r"\1t", text)
    return _SPACES.sub(" ", text).strip()
