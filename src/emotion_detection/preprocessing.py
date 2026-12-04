"""Text preprocessing, sequence preparation, and artifact utilities shared by training and inference."""

from __future__ import annotations

import html
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

if TYPE_CHECKING:
    from tensorflow.keras.preprocessing.text import Tokenizer

PAD_TOKEN = "<PAD>"
PAD_INDEX = 0
OOV_TOKEN = "<OOV>"
OOV_INDEX = 1

DEFAULT_MAX_LENGTH = 41
DEFAULT_MIN_WORD_FREQ = 2
DEFAULT_PADDING = "post"
DEFAULT_TRUNCATING = "post"

# Real HTML tags and URLs (primarily encountered in raw user messages at inference).
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")

# Pre-stripped HTML/link boilerplate fragments found in dair-ai/emotion.
# Note: we remove the markup/link tokens themselves rather than truncating everything
# after "http", because a few rows (e.g. "i a href http feeling groggy") carry the
# emotional words after "http".
_MARKUP_PHRASE_RE = re.compile(
    r"\b(?:"
    r"a\s+class\s+url\s+fn\s+n|"
    r"a\s+href|"
    r"rel\s+bookmark|"
    r"rel\s+nofollow|"
    r"target\s+blank|"
    r"img\s+width\s+height\s+src|"
    r"link\s+rel\s+stylesheet(?:\s+type\s+text\s+css)?|"
    r"script\s+(?:type\s+text\s+javascript\s+)?src"
    r")\b"
)
_LINK_TOKEN_RE = re.compile(r"\b(?:https?|href|www|img|src|nofollow)\b")

# Contraction normalization covering:
# 1) standard apostrophe forms typed at inference ("don't", "can't", "i'm"),
# 2) apostrophe-dropped forms in dair-ai/emotion ("dont", "cant", "im"),
# 3) space-split forms in dair-ai/emotion ("don t", "can t", "i m").
# Ambiguous bare words such as "ill" (sick), "id" (identity), "its" (possessive),
# "won" (past of win), and "haven" (noun) are only expanded when an apostrophe or
# split suffix makes the contraction unambiguous.
_CONTRACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in [
        # Negative contractions -> explicit "not" so negations share one representation
        (r"\bwon(?:'t|\s+t|t)\b", "will not"),
        (r"\bcan(?:'t|\s+t|not|t)\b", "can not"),
        (r"\bshan(?:'t|\s+t|t)\b", "shall not"),
        (r"\bain(?:'t|\s+t|t)\b", "is not"),
        (r"\bdon(?:'t|\s+t|t)\b", "do not"),
        (r"\bdoesn(?:'t|\s+t|t)\b", "does not"),
        (r"\bdidn(?:'t|\s+t|t)\b", "did not"),
        (r"\bisn(?:'t|\s+t|t)\b", "is not"),
        (r"\baren(?:'t|\s+t|t)\b", "are not"),
        (r"\bwasn(?:'t|\s+t|t)\b", "was not"),
        (r"\bweren(?:'t|\s+t|t)\b", "were not"),
        (r"\bhaven(?:'t|\s+t|t)\b", "have not"),
        (r"\bhasn(?:'t|\s+t|t)\b", "has not"),
        (r"\bhadn(?:'t|\s+t|t)\b", "had not"),
        (r"\bwouldn(?:'t|\s+t|t)\b", "would not"),
        (r"\bcouldn(?:'t|\s+t|t)\b", "could not"),
        (r"\bshouldn(?:'t|\s+t|t)\b", "should not"),
        (r"\bmustn(?:'t|\s+t|t)\b", "must not"),
        (r"\bneedn(?:'t|\s+t|t)\b", "need not"),
        # Common pronoun/auxiliary contractions
        (r"\bi(?:'m|\s+m)\b|\bim\b", "i am"),
        (r"\bi(?:'ve|\s+ve)\b|\bive\b", "i have"),
        (r"\bi(?:'ll|\s+ll)\b", "i will"),
        (r"\bi(?:'d|\s+d)\b", "i would"),
        (r"\byou(?:'re|\s+re)\b|\byoure\b", "you are"),
        (r"\byou(?:'ve|\s+ve)\b|\byouve\b", "you have"),
        (r"\byou(?:'ll|\s+ll)\b", "you will"),
        (r"\byou(?:'d|\s+d)\b", "you would"),
        (r"\bwe(?:'re|\s+re)\b", "we are"),
        (r"\bwe(?:'ve|\s+ve)\b|\bweve\b", "we have"),
        (r"\bwe(?:'ll|\s+ll)\b", "we will"),
        (r"\bthey(?:'re|\s+re)\b|\btheyre\b", "they are"),
        (r"\bthey(?:'ve|\s+ve)\b|\btheyve\b", "they have"),
        (r"\bthey(?:'ll|\s+ll)\b", "they will"),
        (r"\bit(?:'s|\s+s)\b", "it is"),
        (r"\bthat(?:'s|\s+s)\b|\bthats\b", "that is"),
        (r"\bthere(?:'s|\s+s)\b|\btheres\b", "there is"),
        (r"\bwhat(?:'s|\s+s)\b|\bwhats\b", "what is"),
        (r"\bhe(?:'s|\s+s)\b|\bhes\b", "he is"),
        (r"\bshe(?:'s|\s+s)\b|\bshes\b", "she is"),
        (r"\blet's\b", "let us"),
    ]
)

_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean a single English message deterministically while preserving negations.

    Applies the exact same rules during training and inference:
    1. Lowercase and normalize typographic apostrophes.
    2. Strip HTML tags (`<...>`) and URLs (`http(s)://...`, `www....`).
    3. Remove pre-tokenized HTML/URL leftovers (`a href`, `http`, `href`, `www`, `img`, `src`, etc.).
    4. Expand contractions and unify negative forms (`don't` / `dont` / `don t` -> `do not`).
    5. Retain lowercase ASCII letters and single spaces (`[a-z ]`).
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}.")

    cleaned = html.unescape(text).lower()
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MARKUP_PHRASE_RE.sub(" ", cleaned)
    cleaned = _LINK_TOKEN_RE.sub(" ", cleaned)

    for pattern, replacement in _CONTRACTION_RULES:
        cleaned = pattern.sub(replacement, cleaned)

    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def clean_texts(texts: Iterable[str]) -> list[str]:
    """Apply `clean_text` to an iterable of raw strings."""
    return [clean_text(text) for text in texts]


def tokenize_for_word2vec(texts: Iterable[str], *, already_cleaned: bool = True) -> list[list[str]]:
    """Split messages into token lists for Gensim Word2Vec training."""
    source = texts if already_cleaned else clean_texts(texts)
    return [text.split() for text in source]


def fit_tokenizer(
    train_texts: Iterable[str],
    *,
    min_word_freq: int = DEFAULT_MIN_WORD_FREQ,
    max_vocab_size: int | None = None,
    oov_token: str = OOV_TOKEN,
    already_cleaned: bool = True,
) -> tuple[Tokenizer, dict[str, int]]:
    """Fit a Keras Tokenizer on `train` texts only and cap vocabulary deterministically.

    Index 0 is reserved for `<PAD>`, index 1 is `<OOV>`, and indices `2 .. vocab_size - 1`
    hold words occurring at least `min_word_freq` times in `train` (optionally capped by
    `max_vocab_size`). Filtering out frequency-1 words avoids row-order tie-breaking,
    drops one-off typos/domain leftovers, and ensures `<OOV>` appears during training
    so its embedding vector is learned.
    """
    if min_word_freq < 1:
        raise ValueError("min_word_freq must be >= 1.")

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from tensorflow.keras.preprocessing.text import Tokenizer

    cleaned_train = list(train_texts) if already_cleaned else clean_texts(train_texts)

    # Verify strict tie-free boundary or deterministic ordering by sorting word frequencies
    # before fitting if needed; Keras Tokenizer ranks strictly by frequency, and cutting at
    # count >= min_word_freq includes the entire frequency tier without arbitrary ties.
    tokenizer = Tokenizer(filters="", lower=True, split=" ", oov_token=oov_token)
    tokenizer.fit_on_texts(cleaned_train)

    eligible_words = sum(count >= min_word_freq for count in tokenizer.word_counts.values())
    # +2 accounts for index 0 (<PAD>) and index 1 (<OOV>).
    vocab_size = eligible_words + 2
    if max_vocab_size is not None:
        if max_vocab_size < 2:
            raise ValueError("max_vocab_size must be >= 2 to accommodate <PAD> and <OOV>.")
        vocab_size = min(vocab_size, max_vocab_size)

    tokenizer.num_words = vocab_size

    stats = {
        "total_distinct_words": len(tokenizer.word_counts),
        "total_word_occurrences": int(sum(tokenizer.word_counts.values())),
        "hapax_words_freq_1": sum(count == 1 for count in tokenizer.word_counts.values()),
        "kept_words": vocab_size - 2,
        "vocab_size": vocab_size,
        "min_word_freq": min_word_freq,
    }
    return tokenizer, stats


def get_vocabulary(tokenizer: Tokenizer) -> dict[str, int]:
    """Return active `{token: index}` entries strictly within `tokenizer.num_words`.

    Note: `<PAD>` is implicitly index 0 and is not part of `tokenizer.word_index`.
    `<OOV>` is index 1, and in-vocabulary words occupy `2 .. vocab_size - 1`.
    """
    limit = tokenizer.num_words
    if limit is None:
        return dict(tokenizer.word_index)
    return {word: idx for word, idx in tokenizer.word_index.items() if idx < limit}


def texts_to_padded_sequences(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    padding: str = DEFAULT_PADDING,
    truncating: str = DEFAULT_TRUNCATING,
    already_cleaned: bool = False,
) -> np.ndarray:
    """Convert raw or cleaned texts to `int32` padded sequence arrays of shape `(N, max_length)`."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from keras.utils import pad_sequences

    cleaned = list(texts) if already_cleaned else clean_texts(texts)
    sequences = tokenizer.texts_to_sequences(cleaned)
    padded = pad_sequences(
        sequences,
        maxlen=max_length,
        padding=padding,
        truncating=truncating,
        value=PAD_INDEX,
        dtype="int32",
    )
    return np.asarray(padded, dtype=np.int32)


def compute_balanced_class_weights(labels: Iterable[int]) -> dict[int, float]:
    """Compute balanced scikit-learn class weights on `train` integer labels."""
    y = np.asarray(list(labels), dtype=np.int64)
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def sequence_oov_stats(sequences: list[list[int]] | np.ndarray) -> dict[str, float]:
    """Compute non-padding token count, OOV token count, and OOV percentage."""
    total_tokens = 0
    oov_tokens = 0
    for seq in sequences:
        for token_id in seq:
            tid = int(token_id)
            if tid == PAD_INDEX:
                continue
            total_tokens += 1
            if tid == OOV_INDEX:
                oov_tokens += 1
    oov_percent = (oov_tokens / total_tokens * 100.0) if total_tokens else 0.0
    return {
        "non_pad_tokens": total_tokens,
        "oov_tokens": oov_tokens,
        "oov_percent": round(oov_percent, 4),
    }


def save_preprocessing_artifacts(
    artifact_dir: str | Path,
    *,
    tokenizer: Tokenizer,
    label_names: list[str],
    class_weights: dict[int, float],
    config: dict[str, Any],
) -> dict[str, Path]:
    """Persist tokenizer, label mapping, class weights, and preprocessing config."""
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = out_dir / "tokenizer.json"
    label_map_path = out_dir / "label_mapping.json"
    class_weights_path = out_dir / "class_weights.json"
    config_path = out_dir / "preprocessing_config.json"

    tokenizer_path.write_text(tokenizer.to_json(), encoding="utf-8")

    label_mapping = {
        "label_names": list(label_names),
        "id_to_label": {str(i): name for i, name in enumerate(label_names)},
        "label_to_id": {name: i for i, name in enumerate(label_names)},
    }
    label_map_path.write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")

    cw_payload = {
        "by_id": {str(cls): round(weight, 6) for cls, weight in sorted(class_weights.items())},
        "by_emotion": {
            label_names[cls]: round(weight, 6) for cls, weight in sorted(class_weights.items())
        },
    }
    class_weights_path.write_text(json.dumps(cw_payload, indent=2), encoding="utf-8")

    full_config = {
        "pad_token": PAD_TOKEN,
        "pad_index": PAD_INDEX,
        "oov_token": tokenizer.oov_token or OOV_TOKEN,
        "oov_index": OOV_INDEX,
        "vocab_size": int(tokenizer.num_words) if tokenizer.num_words else len(tokenizer.word_index) + 1,
        **config,
    }
    config_path.write_text(json.dumps(full_config, indent=2), encoding="utf-8")

    return {
        "tokenizer": tokenizer_path,
        "label_mapping": label_map_path,
        "class_weights": class_weights_path,
        "config": config_path,
    }


def load_preprocessing_artifacts(artifact_dir: str | Path) -> dict[str, Any]:
    """Reload saved preprocessing artifacts for modeling, evaluation, or inference."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    in_dir = Path(artifact_dir)
    tokenizer = tokenizer_from_json((in_dir / "tokenizer.json").read_text(encoding="utf-8"))
    label_mapping = json.loads((in_dir / "label_mapping.json").read_text(encoding="utf-8"))
    cw_raw = json.loads((in_dir / "class_weights.json").read_text(encoding="utf-8"))
    config = json.loads((in_dir / "preprocessing_config.json").read_text(encoding="utf-8"))

    # Ensure num_words is explicitly restored from config
    if "vocab_size" in config:
        tokenizer.num_words = int(config["vocab_size"])

    class_weights = {int(k): float(v) for k, v in cw_raw["by_id"].items()}
    id_to_label = {int(k): v for k, v in label_mapping["id_to_label"].items()}

    return {
        "tokenizer": tokenizer,
        "label_names": label_mapping["label_names"],
        "id_to_label": id_to_label,
        "label_to_id": label_mapping["label_to_id"],
        "class_weights": class_weights,
        "config": config,
    }
