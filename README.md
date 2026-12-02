# Customer Emotion Detection

NLP and deep learning project that classifies short English customer messages into six emotions, to help a support team decide how to handle each message.

> **Status:** work in progress. Dataset acquisition and EDA (notebook 01) are done; preprocessing (notebook 02) is in progress. No model has been trained yet.

## Objectives

- Explore the dataset and study class imbalance.
- Build one preprocessing pipeline shared by training and inference.
- Compare six deep learning configurations on the same test set.
- Select a final model and serve it in a Streamlit application, as a decision-support tool.

## Emotion classes

`sadness` · `joy` · `love` · `anger` · `fear` · `surprise`

The numeric label order is read from the dataset metadata during acquisition and saved with it.

## Dataset

- Source: [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion), configuration `split` (`train`, `validation`, `test`).
- The dataset card describes it as **English Twitter messages**. It is not customer-support data, so performance on this dataset does not guarantee the same performance on real customer messages (domain shift).
- The dataset card restricts use to **educational and research purposes**.
- Data files are not stored in this repository.
- Citation: Saravia et al., *CARER: Contextualized Affect Representations for Emotion Recognition*, EMNLP 2018.

## Installation

Requires **Python 3.12** and Git. 

### Windows (PowerShell)

```powershell
git clone https://github.com/mohamed-elhamdaoui/customer-emotion-detection.git
cd customer-emotion-detection
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

- If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` in the same window, then activate again.
- In Git Bash, activate with `source .venv/Scripts/activate`.
- If installation fails with a "file name too long" error, clone into a short path such as `C:\dev\`, or enable Windows long paths.

### Linux / macOS

Use `python3.12 -m venv .venv` and `source .venv/bin/activate`; the other commands are the same.

### Tested platforms

| Platform | Status |
|---|---|
| Linux, Python 3.12, CPU | Installation tested |
| Windows 64-bit, Python 3.12 | Packages resolve in a cross-platform dry run; not yet installed on a real Windows machine |
| macOS, Google Colab | Not tested |

No GPU is required for setup. TensorFlow versions after 2.10 do not support GPU on native Windows ([TensorFlow install guide](https://tensorflow.org/install/pip)); GPU use requires WSL2.

## Dataset acquisition

From the repository root, with the virtual environment active:

```bash
python scripts/download_data.py                        # saves to data/raw/
python scripts/download_data.py --output-dir D:/data   # custom folder
python scripts/download_data.py --force                # download again and replace
python scripts/download_data.py --revision <commit>    # specific dataset version
python scripts/download_data.py --help
```

Output: `train.parquet`, `validation.parquet`, `test.parquet` and `dataset_metadata.json` (commit hash, features, label names, split sizes, file checksums).

- The text and labels are saved unchanged. Each saved split is compared with the loaded data before being kept.
- If a complete download already exists and its checksums match, nothing is downloaded.
- Incomplete or modified files are reported and only replaced with `--force`.
- Git ignores `data/raw/` and all `*.parquet` files. If you choose a custom folder inside the repository, check `git status` so the metadata file is not committed.

## Repository structure

```text
customer-emotion-detection/
├── data/
│   ├── raw/                  original dataset (not committed)
│   └── processed/            preprocessed data (not committed)
├── notebooks/                01 (EDA) done, 02 in progress, 03 to 05 placeholders
├── scripts/
│   ├── create_structure.sh   creates missing folders and placeholders
│   └── download_data.py      dataset acquisition
├── src/emotion_detection/    reusable code (preprocessing, models, inference)
├── artifacts/
│   ├── preprocessing/        tokenizer, label mapping, configuration
│   ├── models/               trained experiment models
│   └── final/                self-contained inference bundle
├── reports/
│   ├── figures/
│   └── metrics/
├── app/streamlit_app.py      placeholder for now
├── pyproject.toml
├── requirements.txt
└── README.md
```

The structure is already in the repository. `bash scripts/create_structure.sh` (Git Bash on Windows) only restores missing items and never overwrites existing files.

## Workflow

1. `01_data_loading_eda`: data audit (missing values, duplicates, conflicting labels, overlap between splits) and EDA.
2. `02_preprocessing_sequences`: text cleaning that keeps negations, tokenization, padding, class imbalance strategy.
3. `03_keras_embedding`: first two models.
4. `04_word2vec_experiments`: Word2Vec training and four models.
5. `05_evaluation_comparison`: common evaluation and model selection.
6. Streamlit application.

## Planned experiments

| # | Embedding | Recurrent layer |
|---|---|---|
| 1 | Keras Embedding | SimpleRNN |
| 2 | Keras Embedding | LSTM |
| 3 | Word2Vec CBOW (fine-tuned) | SimpleRNN |
| 4 | Word2Vec CBOW (fine-tuned) | LSTM |
| 5 | Word2Vec Skip-Gram (fine-tuned) | SimpleRNN |
| 6 | Word2Vec Skip-Gram (fine-tuned) | LSTM |

Metrics: accuracy, per-class precision, recall and F1, Macro-F1, Weighted-F1 and confusion matrices.

## Reproducibility

- Use Python 3.12 and the pinned versions in `requirements.txt`. Only direct dependencies are pinned, so environments may differ in transitive packages.
- Data version: `dataset_metadata.json` records the exact commit hash. To get the same version on another machine, pass it with `--revision`.
- Fit the tokenizer, Word2Vec and class weights on `train` only. Use `validation` for model choices and keep `test` for the final evaluation.
- Seeds and configurations will be recorded with each experiment. Identical results are not guaranteed across different hardware.
