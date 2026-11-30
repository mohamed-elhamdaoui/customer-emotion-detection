"""Download the original dair-ai/emotion dataset and save it as Parquet files.

The data is saved exactly as published: no cleaning, no deduplication,
no rebalancing and no new splits.

Usage (from the repository root):
    python scripts/download_data.py
    python scripts/download_data.py --output-dir some/other/folder
    python scripts/download_data.py --force
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

DATASET_ID = "dair-ai/emotion"
CONFIG_NAME = "split"  # the other config, "unsplit", is not used in this project
SPLITS = ("train", "validation", "test")
METADATA_FILE = "dataset_metadata.json"

# Built from this file's location, so it works on any machine.
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def parse_args():
    parser = argparse.ArgumentParser(description=f"Download {DATASET_ID}.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="destination folder (default: <repo>/data/raw)")
    parser.add_argument("--revision",
                        help="branch, tag or commit hash on Hugging Face (default: main)")
    parser.add_argument("--force", action="store_true",
                        help="download again and replace the existing files")
    return parser.parse_args()


def file_sha256(path):
    """Return a fingerprint of the file content, used to detect any change."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_valid_metadata(output_dir):
    """Return the metadata of a complete and unchanged download, else None."""
    try:
        metadata = json.loads((output_dir / METADATA_FILE).read_text(encoding="utf-8"))
        for split in SPLITS:
            info = metadata["splits"][split]
            if file_sha256(output_dir / info["file"]) != info["sha256"]:
                return None
        return metadata
    except (OSError, ValueError, KeyError, TypeError):
        return None


def has_any_output(output_dir):
    names = [f"{split}.parquet" for split in SPLITS] + [METADATA_FILE]
    return any((output_dir / name).exists() for name in names)


def download(revision, force):
    """Return (dataset, commit_hash) for the requested revision."""
    # Imported here so that --help and the "already downloaded" check stay fast.
    from datasets import load_dataset
    from huggingface_hub import HfApi

    # Resolve names such as "main" to a commit hash, then load exactly that commit.
    commit_hash = HfApi().dataset_info(DATASET_ID, revision=revision).sha
    # With --force, ignore the Hugging Face local cache and fetch the files again.
    mode = "force_redownload" if force else "reuse_dataset_if_exists"
    dataset = load_dataset(DATASET_ID, CONFIG_NAME, revision=commit_hash,
                           download_mode=mode)
    return dataset, commit_hash


def save(dataset, commit_hash, requested_revision, output_dir):
    """Write all files to a temporary folder first, then move them into place."""
    import datasets
    import pyarrow.parquet as pq

    if set(dataset.keys()) != set(SPLITS):
        raise ValueError(f"Expected splits {SPLITS}, got {tuple(dataset.keys())}.")

    train_info = dataset["train"].info
    metadata = {
        "dataset_id": DATASET_ID,
        "config": CONFIG_NAME,
        "requested_revision": requested_revision,
        "commit_hash": commit_hash,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets_version": datasets.__version__,
        "description": train_info.description,
        "license": train_info.license,
        "citation": train_info.citation,
        "homepage": train_info.homepage,
        "label_names": getattr(dataset["train"].features.get("label"), "names", None),
        "splits": {},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".tmp-") as tmp:
        tmp_dir = Path(tmp)
        for split in SPLITS:
            data = dataset[split]
            file_name = f"{split}.parquet"
            data.to_parquet(str(tmp_dir / file_name))

            # Read the file back and compare every value with the source.
            saved = pq.read_table(tmp_dir / file_name)
            original = data.with_format("arrow")[:]
            if saved.to_pydict() != original.to_pydict():
                raise ValueError(f"Saved '{split}' split differs from the source.")

            metadata["splits"][split] = {
                "file": file_name,
                "num_rows": data.num_rows,
                "num_columns": data.num_columns,
                "columns": data.column_names,
                "features": {name: str(feature) for name, feature in data.features.items()},
                "sha256": file_sha256(tmp_dir / file_name),
            }

        (tmp_dir / METADATA_FILE).write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

        # The metadata marks a complete download: remove the old one first and
        # move the new one last, so an interruption is detected on the next run.
        (output_dir / METADATA_FILE).unlink(missing_ok=True)
        for split in SPLITS:
            os.replace(tmp_dir / f"{split}.parquet", output_dir / f"{split}.parquet")
        os.replace(tmp_dir / METADATA_FILE, output_dir / METADATA_FILE)

    return metadata


def print_report(metadata, output_dir):
    print(f"Dataset : {metadata['dataset_id']} (config: {metadata['config']})")
    print(f"Commit  : {metadata['commit_hash']}")
    print(f"Folder  : {output_dir}")
    print(f"Labels  : {metadata['label_names']}")
    for split, info in metadata["splits"].items():
        print(f"  {split:<10} rows={info['num_rows']:<7} columns={info['num_columns']}")
    print(f"Features: {metadata['splits']['train']['features']}")


def main():
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()

    if not args.force:
        metadata = load_valid_metadata(output_dir)
        if metadata:
            stored = (metadata.get("requested_revision"), metadata.get("commit_hash"))
            if args.revision and args.revision not in stored:
                print(f"Error: existing data comes from revision {stored[1]}. "
                      "Use --force to replace it.", file=sys.stderr)
                return 1
            print("Dataset already downloaded and verified. Nothing to download.")
            print_report(metadata, output_dir)
            return 0
        if has_any_output(output_dir):
            print(f"Error: files in {output_dir} are incomplete or were modified. "
                  "Use --force to replace them.", file=sys.stderr)
            return 1

    revision = args.revision or "main"
    try:
        dataset, commit_hash = download(revision, args.force)
        metadata = save(dataset, commit_hash, revision, output_dir)
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        return 130
    except Exception as error:  # top level: show a readable message, exit non-zero
        print(f"Error: {type(error).__name__}: {error}", file=sys.stderr)
        print("Check your internet connection, the revision, the installed "
              "requirements and write access to the output folder.", file=sys.stderr)
        return 1

    print("Download complete.")
    print_report(metadata, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
