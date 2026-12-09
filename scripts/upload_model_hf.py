#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=0.34,<2", "weathergen-common"]
# [tool.uv]
# exclude-newer = "2026-11-16T00:00:00Z"
# [tool.uv.sources]
# weathergen-common = { path = "../packages/common", editable = true }
# ///

"""
Upload the model config and checkpoint of a run to a Hugging Face model repository.

The files are taken from the model directory of the run (get_path_model, as for inference)
and uploaded with their names to the <run_id>/ folder of the repository, e.g.
<run_id>/model_<run_id>_latest.json and <run_id>/<run_id>_latest.chkpt. The repository is
created if it does not exist, private unless --no-private is given. The files are downloaded
again with:
    ./scripts/actions.sh download --source hf --run-id <run_id>

Uploading needs a Hugging Face token with write access to the repository:
    uvx --from huggingface_hub hf auth login

Example:
    ./scripts/upload_model_hf.py --run-id mz7oyrr5 --dry-run

TODO: merge this script into upload_experiment.py, the upload counterpart of
download_experiment.py, once that script is in this repository.
"""

import argparse
import logging
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from weathergen.common.config import get_path_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_HF_REPO_ID = "weathergen-dev/test-preprint-model"


def get_model_files(model_dir: Path, run_id: str, mini_epoch: int | None) -> list[Path]:
    """
    Returns the model config and checkpoint of the given mini-epoch (latest if None) in
    model_dir. If files are missing, the error lists the checkpoints that exist in model_dir.
    """
    epoch_id = "latest" if mini_epoch is None else f"chkpt{mini_epoch:05d}"
    files = [
        model_dir / f"model_{run_id}_{epoch_id}.json",
        model_dir / f"{run_id}_{epoch_id}.chkpt",
    ]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        available = sorted(p.name for p in model_dir.glob(f"{run_id}_*.chkpt"))
        raise FileNotFoundError(
            f"Missing files in {model_dir}: {missing}. Available checkpoints: "
            f"{available or 'none'}. Select one with --mini-epoch <n>."
        )
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--run-id", required=True, help="Run ID of the model to upload.")
    parser.add_argument(
        "--mini-epoch",
        type=int,
        help=(
            "Mini-epoch of the checkpoint to upload, as in inference. Defaults to the latest "
            "checkpoint, which runs only write every 250 batches within a mini-epoch."
        ),
    )
    parser.add_argument("--repo-id", default=_HF_REPO_ID, help="Default: %(default)s.")
    parser.add_argument(
        "--model-dir", type=Path, help="Directory with the model files; defaults to the run's."
    )
    parser.add_argument(
        "--private",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Visibility of the repository if it is created; existing ones are unchanged.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only list the files to upload.")
    args = parser.parse_args()

    model_dir = args.model_dir or get_path_model(run_id=args.run_id)
    files = get_model_files(model_dir.expanduser().resolve(), args.run_id, args.mini_epoch)
    for f in files:
        logger.info("%s (%.2f GB) -> %s/%s/", f, f.stat().st_size / 1e9, args.repo_id, args.run_id)
    if args.dry_run:
        return

    api = HfApi()
    logger.info("Logged in to Hugging Face as %s", api.whoami()["name"])
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    commit = api.create_commit(
        repo_id=args.repo_id,
        repo_type="model",
        operations=[
            CommitOperationAdd(path_in_repo=f"{args.run_id}/{f.name}", path_or_fileobj=f)
            for f in files
        ],
        commit_message=f"Upload {args.run_id}: {', '.join(f.name for f in files)}",
    )
    logger.info("Uploaded to %s", commit.commit_url)


if __name__ == "__main__":
    main()
