```
# Make sure you have a recent version of gcc in your environment
# Make sure your python includes cpython (if you do not use uv's python)

# install uv 
# The project needs exactly uv 0.13.7 (required-version in pyproject.toml).
# Suggested solution for HPC systems:
%>curl -LsSf https://astral.sh/uv/0.13.7/install.sh | sh
# If you already have another uv version from this installer:
%>uv self update 0.13.7
# A uv from Homebrew cannot switch to a chosen version: use the installer
# above and make sure its uv (~/.local/bin) comes first in your PATH.
 
# git clone / fork WeatherGenerator repo
%>cd WeatherGenerator
%>./scripts/actions.sh sync
 
 
%>uv run train
```

# Trained models

! TODO: This is currently still private !

Trained models are shared in the Hugging Face repository
[`weathergen-dev/test-preprint-model`](https://huggingface.co/weathergen-dev/test-preprint-model),
one folder per run: `<run_id>/model_<run_id>_latest.json` (the model config) and
`<run_id>/<run_id>_latest.chkpt` (the checkpoint).

## Download a model

Inference looks for the model in `<path_shared_working_dir>/models/<run_id>/`, where
`path_shared_working_dir` is set in the private config. Download it there and run inference:

```
./scripts/actions.sh download --source hf --run-id <run_id> --output-dir <path_shared_working_dir>/models
uv run inference --from-run-id <run_id>
```

Files that are already there are skipped. A different file with the same name is never
overwritten. `--mini-epoch <n>` downloads the checkpoint of mini-epoch `n` instead of the latest
one, which short runs do not have. `--repo-id` selects another Hugging Face repository.

## Share a model on Hugging Face

Uploading needs write access to the repository. Log in once with a Hugging Face token that has
write access:

```
uvx --from huggingface_hub hf auth login
```

Check which files will be uploaded, then upload them:

```
./scripts/upload_model_hf.py --run-id <run_id> --dry-run
./scripts/upload_model_hf.py --run-id <run_id>
```

The files are taken from the model directory of the run, where inference looks for them.
`--model-dir` uploads from another directory, and `--mini-epoch <n>` uploads the checkpoint of
mini-epoch `n` instead of the latest one, which short runs do not have. The script does not
create repositories: without a token or write access, or for a repository that does not exist,
the upload fails with an error.
