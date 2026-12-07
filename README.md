# Customer Emotion Detection

## What is this?

A company receives many customer messages (reviews, chat, e-mails, social media) and cannot read them all. This tool reads a short English message, finds its main emotion among six, and suggests how a support team could handle it. It is a **decision-support tool**: it suggests, a person decides.

![Customer Emotion Detection app](docs/app_screenshot.png)

| Emotion detected | Suggested action |
|---|---|
| Sadness | Commercial gesture and empathetic reply |
| Joy | Loyalty offer and review request |
| Love | Invite to the ambassador programme |
| Anger | Priority escalation to a senior advisor |
| Fear | Reassurance and dedicated support |
| Surprise | Manual analysis and product feedback |

**What it can do:** classify one message or a file of messages (.txt or .csv), show the model scores, and flag unclear messages for human review.

**What it cannot do:** it does not replace an advisor. It was trained on Twitter messages, not real customer messages, and it can be wrong even with a high score. Important cases must be checked by a person.

**Try it:** see [Run the application](#run-the-application).

## Technical overview

NLP and deep learning project that classifies short English customer messages into six emotions, to help a support team decide how to handle each message.

> **Status:** the six configurations are trained, evaluated once on the test split, and the final model is served in a Streamlit app. Validation results are in notebooks 03, 04a, 04b and 04; test results are in notebook 05.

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
├── notebooks/                01, 02, 03, 03a, 04a, 04b, 04, 05
├── scripts/
│   ├── create_structure.sh   creates missing folders and placeholders
│   └── download_data.py      dataset acquisition
├── src/emotion_detection/    reusable code (preprocessing, models, inference)
├── artifacts/
│   ├── preprocessing/        tokenizer, label mapping, configuration
│   ├── models/               trained experiment models (not committed)
│   └── final/                reserved, currently unused
├── models/final/             final model used by the app (tracked, 25 MB)
├── reports/
│   ├── figures/
│   └── metrics/
├── app/streamlit_app.py      Streamlit application
├── pyproject.toml
├── requirements.txt
└── README.md
```

The structure is already in the repository. `bash scripts/create_structure.sh` (Git Bash on Windows) only restores missing items and never overwrites existing files.

## Workflow

1. `01_data_loading_eda`: data audit (missing values, duplicates, conflicting labels, overlap between splits) and EDA.
2. `02_preprocessing_sequences`: text cleaning that keeps negations, tokenization, padding, class imbalance strategy.
3. `03_keras_embedding`: Keras Embedding with SimpleRNN and LSTM (`03a` is an early SimpleRNN baseline kept as a record).
4. `04a_word2vec_cbow` and `04b_word2vec_skipgram`: Word2Vec training and four models; `04_word2vec_experiments` compares CBOW and Skip-Gram on validation.
5. `05_evaluation_comparison`: the six frozen configurations evaluated once on test, and the final model choice.
6. Streamlit application (`app/streamlit_app.py`) using `src/emotion_detection/inference.py`.

## Experiments and test results

| # | Embedding | Recurrent layer |
|---|---|---|
| 1 | Keras Embedding | SimpleRNN |
| 2 | Keras Embedding | LSTM |
| 3 | Word2Vec CBOW (fine-tuned) | SimpleRNN |
| 4 | Word2Vec CBOW (fine-tuned) | LSTM |
| 5 | Word2Vec Skip-Gram (fine-tuned) | SimpleRNN |
| 6 | Word2Vec Skip-Gram (fine-tuned) | LSTM |

For each configuration, the variant (with or without balanced class weights) was chosen on validation macro-F1, then the test split was used once. Test results (`reports/metrics/final_test_summary.csv`):

| Configuration | Class weights | Test accuracy | Test macro-F1 |
|---|---|---|---|
| **Skip-Gram + LSTM (final model)** | balanced | 0.9285 | 0.8956 |
| CBOW + LSTM | balanced | 0.9270 | 0.8926 |
| Skip-Gram + SimpleRNN | none | 0.9140 | 0.8700 |
| Keras Embedding + LSTM | none | 0.9030 | 0.8512 |
| Keras Embedding + SimpleRNN | balanced | 0.8230 | 0.7545 |
| CBOW + SimpleRNN | none | 0.8005 | 0.6251 |

The final model is Word2Vec Skip-Gram + LSTM. Its gap with CBOW + LSTM (0.003 macro-F1) is within the noise of a single seed; it was chosen on the recall of the critical classes (fear, surprise), as explained in notebook 05. The CBOW + SimpleRNN runs reached the 15-epoch cap without converging, so their low score does not show that CBOW is a weak embedding.

Metrics: accuracy, per-class precision, recall and F1, Macro-F1, Weighted-F1 and confusion matrices.

## Run the application

The final model (`models/final/`) and the preprocessing files (`artifacts/preprocessing/`) are tracked in Git, so the app runs after installation without retraining:

```bash
streamlit run app/streamlit_app.py
```

The app accepts one message or a `.txt` / `.csv` file (first 200 messages), shows the model scores, a suggested business action, and flags low-confidence or unknown-word messages for human review. The review threshold (0.60) is a configurable display setting and was not tuned on validation. It is a decision-support tool, not an automatic decision maker.

## Result files in `reports/`

| Files | Source |
|---|---|
| `metrics/emb_*` | notebook 03 (Keras Embedding, validation) |
| `metrics/w2v_cbow_*` and `figures/w2v_cbow_*` | notebook 04a |
| `metrics/w2v_skipgram_*` and `figures/w2v_skipgram_*` | notebook 04b |
| `metrics/w2v_comparison_val.csv` | notebook 04 |
| `metrics/final_*` and `figures/final_test_confusions.png` | notebook 05 (test) |

## Limits

- One seed per configuration; differences below about 0.01 macro-F1 are not conclusive.
- Fear recall of the final model is 0.8616 on test: about one fear message in seven is missed, so human review stays necessary.
- The largest confusions of the final model on test are joy predicted as love (52 messages) and fear predicted as surprise (19 messages).
- The data is Twitter text, not customer-support messages (domain shift).
- High scores are not a guarantee. In an informal check of a few sentences we wrote ourselves (not an evaluation), a worried message about a payment and a message about loving the shop were both predicted as joy with a score of 0.90, and the review flag did not appear. The review threshold does not catch confident mistakes.

## Reproducibility

- Use Python 3.12 and the pinned versions in `requirements.txt`. Only direct dependencies are pinned, so environments may differ in transitive packages.
- Data version: `dataset_metadata.json` records the exact commit hash. To get the same version on another machine, pass it with `--revision`.
- Fit the tokenizer, Word2Vec and class weights on `train` only. Use `validation` for model choices and keep `test` for the final evaluation.
- Seeds and configurations will be recorded with each experiment. Identical results are not guaranteed across different hardware.
