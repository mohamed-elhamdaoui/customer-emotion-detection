"""Word2Vec training and Keras embedding matrix, shared by CBOW and Skip-Gram."""
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

from emotion_detection.model_builder import DEFAULT_EMBEDDING_DIM, DEFAULT_SEED
from emotion_detection.preprocessing import (
    PAD_INDEX,
    get_vocabulary,
    load_preprocessing_artifacts,
    tokenize_for_word2vec,
)

WORD2VEC_CONFIG = {
    "vector_size": DEFAULT_EMBEDDING_DIM,
    "window": 5,
    "min_count": 2,
    "epochs": 20,
    "seed": DEFAULT_SEED,
    "workers": 1,
}


def load_train_corpus(root):
    """Return preprocessing artifacts, the train frame and its token lists."""
    root = Path(root)
    artifacts = load_preprocessing_artifacts(root / "artifacts" / "preprocessing")
    frame = pd.read_parquet(root / "data" / "processed" / "train.parquet")
    tokens = tokenize_for_word2vec(frame["text"], already_cleaned=False)
    return artifacts, frame, tokens


def train_word2vec(train_tokens, sg):
    """Train on train tokens only. sg=0 is CBOW, sg=1 is Skip-Gram."""
    if sg not in (0, 1):
        raise ValueError("sg must be 0 (CBOW) or 1 (Skip-Gram)")
    return Word2Vec(sentences=train_tokens, sg=sg, **WORD2VEC_CONFIG)


def build_embedding_matrix(w2v, tokenizer, vocab_size, seed=DEFAULT_SEED):
    """Align Word2Vec vectors with Keras tokenizer indices."""
    rng = np.random.default_rng(seed)
    matrix = rng.uniform(-0.05, 0.05, size=(vocab_size, w2v.wv.vector_size)).astype("float32")
    matrix[PAD_INDEX] = 0.0
    vocabulary = get_vocabulary(tokenizer)
    missing = []
    for word, index in vocabulary.items():
        if word in w2v.wv:
            matrix[index] = w2v.wv[word]
        else:
            missing.append(word)
    covered = len(vocabulary) - len(missing)
    stats = {
        "vocabulary_words": len(vocabulary),
        "covered_words": covered,
        "coverage_percent": round(100 * covered / len(vocabulary), 2),
        "missing_count": len(missing),
        "missing_examples": missing[:10],
    }
    return matrix, stats
