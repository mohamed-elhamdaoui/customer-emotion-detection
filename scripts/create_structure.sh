#!/usr/bin/env bash
# Create the project folders and placeholder files.
# Safe to run several times: existing files are never overwritten.
# Windows: run from Git Bash ->  bash scripts/create_structure.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Create a file only if it does not exist; content is read from stdin.
create_file() {
  if [ -e "$1" ]; then
    echo "skip    $1"
    cat > /dev/null
  else
    cat > "$1"
    echo "create  $1"
  fi
}

mkdir -p data/raw data/processed notebooks scripts src/emotion_detection \
         artifacts/preprocessing artifacts/models artifacts/final \
         reports/figures reports/metrics app

# .gitkeep lets Git track folders whose content is ignored or not yet created.
for dir in data/raw data/processed artifacts/preprocessing artifacts/models \
           artifacts/final reports/figures reports/metrics; do
  create_file "$dir/.gitkeep" < /dev/null
done

# An empty .ipynb is not a valid notebook, so write a minimal valid one.
create_notebook() {
  create_file "notebooks/$1.ipynb" <<JSON
{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "title",
   "metadata": {},
   "source": ["# $2\n", "\n", "Placeholder: not implemented yet."]
  }
 ],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python"}
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
JSON
}

create_notebook 01_data_loading_eda         "01 - Data Loading and EDA"
create_notebook 02_preprocessing_sequences  "02 - Preprocessing and Sequence Preparation"
create_notebook 03_keras_embedding          "03 - Keras Embedding: SimpleRNN and LSTM"
create_notebook 04_word2vec_experiments     "04 - Word2Vec: CBOW and Skip-Gram with SimpleRNN and LSTM"
create_notebook 05_evaluation_comparison    "05 - Evaluation and Comparison"

create_file src/emotion_detection/__init__.py <<'PY'
"""Reusable code for the Customer Emotion Detection project."""
PY
create_file src/emotion_detection/preprocessing.py <<'PY'
"""Text preprocessing shared by training and inference. Not implemented yet."""
PY
create_file src/emotion_detection/model_builder.py <<'PY'
"""Model definitions. Not implemented yet."""
PY
create_file src/emotion_detection/inference.py <<'PY'
"""Loading saved artifacts and predicting. Not implemented yet."""
PY
create_file app/streamlit_app.py <<'PY'
"""Streamlit application. Not implemented yet."""
PY

for file in scripts/download_data.py README.md PROJECT_STATE.md \
            requirements.txt pyproject.toml .gitignore; do
  create_file "$file" < /dev/null
done

echo "Done: $ROOT"
