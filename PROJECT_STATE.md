# PROJECT_STATE

Last updated: 2026-11-30

## Current phase
Phase 1: project initialization, repository design, environment setup, dataset acquisition.
Implementation is done. **Open item:** the real dataset download has not been run yet.
EDA (Phase 2) has not started.

## Decisions
| Decision | Reason |
|---|---|
| Repository name `customer-emotion-detection`, public | Approved by the team |
| The private project brief is not published; it is listed in `.gitignore` | Team decision |
| Single `artifacts/` root (`preprocessing/`, `models/`, `final/`) | Clear save locations, simple ignore rules |
| `scripts/` for runnable programs, `src/emotion_detection/` for importable code, `pyproject.toml` | No `sys.path` workarounds, no duplicated code |
| Whole structure created at once with `scripts/create_structure.sh`, filled phase by phase | Team decision |
| Notebooks created as minimal valid files | A zero-byte `.ipynb` cannot be opened |
| `.gitattributes` forces LF for `*.sh` | Team uses Windows; CRLF breaks Bash |
| Python 3.12, `venv` + `pip`, direct dependencies pinned | Compatibility of TensorFlow and Gensim |
| `keras`, `pyarrow`, `huggingface_hub` listed explicitly | Model files, Parquet, commit hash lookup |
| Dataset configuration `split`; original splits kept | Acquisition must not change the data |
| Final split strategy: **not decided** | Requires the audit in Phase 2 |
| Models ignored by Git for now | Delivery policy for `artifacts/final/` decided after model selection |

## Repository status
- Files prepared and delivered as an archive.
- Git initialization and first commit: to be done on a team machine (own Git identity).
- GitHub repository: not created, nothing pushed.

## Environment status
- Development workspace used for setup: Ubuntu 24.04, 2 CPU, 7.8 GiB RAM, no GPU detected.
- Team machines: Windows. CPU, RAM, GPU and Python version unknown.
- Linux, Python 3.12: dependencies installed; `pip check` clean. Smoke test on synthetic data passed for Word2Vec CBOW and Skip-Gram, SimpleRNN and LSTM (fit, save, load, output shape) and Keras `Tokenizer` with an OOV token.
- Windows: cross-platform dry run resolved the pinned versions. Environment markers are evaluated on the Linux host, so this does not replace a real installation.
- macOS, Colab: not tested.
- Clean copy check (Linux): new virtual environment, `pip install -r requirements.txt`, `pip install -e .`, `pip check`, package import and `download_data.py --help` succeeded; five notebooks pass `nbformat` validation; `.gitignore` excluded test files for the private brief, `.env`, data and model artifacts; the structure script recreated its items in an empty folder and changed nothing on repeated runs.
- `create_structure.sh` has not been run in Git Bash on Windows.

## Dataset acquisition status
- Script: `scripts/download_data.py` implemented.
- Offline tests with **synthetic** data and fake Hugging Face calls: 13/13 passed.
- Real run in the setup workspace: **failed** (network policy blocks huggingface.co, HTTP 403). It exited with code 1 and wrote no output folder.
- **No real data has been downloaded or inspected.** Split sizes and features are not verified.
- Dataset card (not a verification of the data): `split` = 16000 / 2000 / 2000 rows; `unsplit` = 416809 rows; labels 0-5 = sadness, joy, love, anger, fear, surprise; English Twitter messages; educational and research use only.
- Dataset revision is not pinned in the code yet; the default is `main` and the commit hash is recorded at download time.

## Files created
`.gitignore`, `.gitattributes`, `README.md`, `PROJECT_STATE.md`, `requirements.txt`, `pyproject.toml`, `scripts/create_structure.sh`, `scripts/download_data.py`, `.gitkeep` files.

Placeholders only (not implemented): five notebooks, `preprocessing.py`, `model_builder.py`, `inference.py`, `streamlit_app.py`.

Modified existing files: none (new project).

## Completed
- [x] Repository name and architecture approved
- [x] Structure, configuration and documentation
- [x] Download script and offline tests

## Pending
- [ ] Install on Windows with Python 3.12
- [ ] Run the real download and check the report against the dataset card
- [ ] Record the commit hash; set it as the default revision
- [ ] Git init, first commit, GitHub remote, push
- [ ] Phase 2: data audit and EDA (waits for approval)
- [ ] Preprocessing, six models, evaluation, final model, Streamlit app

## Known issues and risks
- Domain shift: Twitter messages versus customer messages.
- The Keras `Tokenizer` is a legacy API; saving and reloading it is not tested yet.
- Training time on CPU has not been measured.

## Next step
On a Windows machine: install the environment, run `python scripts/download_data.py`, and share the full output.

Deadline: 2026-12-04, 17:30.
