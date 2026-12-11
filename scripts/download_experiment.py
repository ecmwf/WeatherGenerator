#!/usr/bin/env -S uv run
# /// script
# dependencies = ["boto3<1.36", "certifi>=2026.10.19", "huggingface_hub>=0.34,<2"]
# [tool.uv]
# exclude-newer = "2026-11-16T00:00:00Z"
# ///

"""Download a WeatherGenerator checkpoint without WeatherGenerator-private."""

import argparse
import logging
import os
import shutil
import time
import uuid
from pathlib import Path

import boto3
import certifi
from botocore import UNSIGNED
from botocore.config import Config
from huggingface_hub import HfApi, hf_hub_download

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ENDPOINT_URL = "https://object-store.os-api.cci1.ecmwf.int"
_BUCKET = "weathergenerator-dev"
_BUCKET_RELEASE = "weathergenerator-release"
_HF_REPO_ID = "weathergen-dev/test-preprint-model"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _refresh_atime_if_size_matches(path: Path, expected_size: int) -> bool:
    if not path.is_file():
        return False

    file_stat = path.stat()
    if file_stat.st_size != expected_size:
        return False

    os.utime(path, ns=(time.time_ns(), file_stat.st_mtime_ns))
    return True


def _check_existing(destination: Path, expected_size: int) -> bool:
    """
    Returns True if destination already exists with the expected size, False if it does not
    exist, and raises FileExistsError if a file with a different size is in the way.
    """
    if not os.path.lexists(destination):
        return False
    if _refresh_atime_if_size_matches(destination, expected_size):
        logger.info("Skipping existing file with matching size: %s", destination)
        return True
    raise FileExistsError(
        f"Refusing to overwrite existing file with an unexpected size: {destination}"
    )


def _install(temporary: Path, destination: Path, expected_size: int) -> None:
    """
    Moves a completed download to destination without overwriting. Both paths must be on the
    same filesystem. A file of the expected size that appeared concurrently is kept.
    """
    downloaded_size = temporary.stat().st_size
    if downloaded_size != expected_size:
        raise OSError(
            f"Downloaded size mismatch for {destination.name}: "
            f"expected {expected_size} bytes, got {downloaded_size}"
        )
    try:
        os.link(temporary, destination)
    except FileExistsError:
        if _refresh_atime_if_size_matches(destination, expected_size):
            logger.info("Another process installed a file with matching size: %s", destination)
            return
        raise FileExistsError(
            f"Refusing to overwrite file created concurrently: {destination}"
        ) from None


def _download_hf(run_id: str, mini_epoch: int | None, repo_id: str, output_dir: Path) -> None:
    """
    Downloads the model config and checkpoint of a run from the <run_id>/ folder of a Hugging
    Face model repository into output_dir/<run_id>/.

    Existing files of the same size are skipped, a file of a different size is never
    overwritten. Files are fetched into a temporary folder inside output_dir/<run_id>/, which
    also takes the huggingface_hub .cache folder, and are linked into place afterwards. If the
    checkpoint is not in the repository, the available checkpoints are listed.
    """
    api = HfApi()
    epoch_id = "latest" if mini_epoch is None else f"chkpt{mini_epoch:05d}"
    names = (f"model_{run_id}_{epoch_id}.json", f"{run_id}_{epoch_id}.chkpt")
    paths = [f"{run_id}/{name}" for name in names]
    infos = {info.path: info for info in api.get_paths_info(repo_id, paths, expand=False)}
    missing = [p for p in paths if p not in infos]
    if missing:
        available = sorted(
            Path(f).name
            for f in api.list_repo_files(repo_id)
            if f.startswith(f"{run_id}/") and f.endswith(".chkpt")
        )
        raise FileNotFoundError(
            f"Not found in {repo_id}: {missing}. Available checkpoints for {run_id}: "
            f"{available or 'none'}. Select one with --mini-epoch <n>."
        )

    output_path = output_dir / run_id
    output_path.mkdir(parents=True, exist_ok=True)
    temp_dir = output_path / f".hf-download-{uuid.uuid4().hex}"
    try:
        for name, path in zip(names, paths, strict=True):
            destination = output_path / name
            size = infos[path].size
            if _check_existing(destination, size):
                continue
            logger.info("Downloading hf://%s/%s", repo_id, path)
            downloaded = hf_hub_download(repo_id, path, local_dir=temp_dir)
            _install(Path(downloaded), destination, size)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    logger.info("Downloaded model artifacts to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Experiment run ID to download.")
    parser.add_argument("--source", choices=("dev", "release", "hf"), default="dev")
    parser.add_argument(
        "--mini-epoch",
        "--epoch",
        dest="mini_epoch",
        type=int,
        help=(
            "Mini-epoch of the checkpoint to download, as in inference. Defaults to the latest "
            "checkpoint, which runs only write every 250 batches within a mini-epoch."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "models",
        help="Directory that will contain the downloaded run directory (default: %(default)s).",
    )
    parser.add_argument(
        "--repo-id",
        default=_HF_REPO_ID,
        help="Hugging Face model repository for --source hf (default: %(default)s).",
    )
    parser.add_argument("--profile", help="Optional AWS profile name.")
    parser.add_argument("--bucket", default=os.environ.get("WEATHERGEN_S3_BUCKET"))
    parser.add_argument(
        "--endpoint-url",
        default=os.environ.get("WEATHERGEN_S3_ENDPOINT", _ENDPOINT_URL),
    )
    args = parser.parse_args()
    if args.source == "hf":
        _download_hf(
            args.run_id, args.mini_epoch, args.repo_id, args.output_dir.expanduser().resolve()
        )
        return
    if args.bucket is None:
        args.bucket = _BUCKET if args.source == "dev" else _BUCKET_RELEASE

    session = boto3.Session(profile_name=args.profile)
    client_config = Config(signature_version=UNSIGNED) if args.bucket == _BUCKET_RELEASE else None
    s3 = session.client(
        "s3",
        region_name="us-east-1",
        endpoint_url=args.endpoint_url,
        verify=certifi.where(),
        config=client_config,
    )
    output_path = args.output_dir.expanduser().resolve() / args.run_id
    output_path.mkdir(parents=True, exist_ok=True)

    if args.mini_epoch is None:
        checkpoint_key = "models/latest.chkpt"
        checkpoint_name = f"{args.run_id}_latest.chkpt"
    else:
        checkpoint_key = f"models/epoch{args.mini_epoch:04d}.chkpt"
        checkpoint_name = f"{args.run_id}_chkpt{args.mini_epoch:05d}.chkpt"

    artifacts = {
        "config.json": output_path / f"model_{args.run_id}.json",
        checkpoint_key: output_path / checkpoint_name,
    }
    for key, destination in artifacts.items():
        prefix = "experiments" if args.bucket == _BUCKET else "checkpoints/atmo/main"
        source = f"{prefix}/{args.run_id}/{key}"
        expected_size = s3.head_object(Bucket=args.bucket, Key=source)["ContentLength"]

        if _check_existing(destination, expected_size):
            continue

        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.download")
        try:
            logger.info("Downloading s3://%s/%s", args.bucket, source)
            s3.download_file(args.bucket, source, str(temporary))

            _install(temporary, destination, expected_size)
        finally:
            temporary.unlink(missing_ok=True)

    logger.info("Downloaded model artifacts to %s", output_path)


if __name__ == "__main__":
    main()
