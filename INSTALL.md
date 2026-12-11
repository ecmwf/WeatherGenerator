# Weather Generator Setup

For consortium developers: the HPC configuration is in the internal WeatherGenerator-private
repository, see its `doc/getting-started.md`.

These steps set up WeatherGenerator on your own machine, for example a workstation or a cloud
machine, and train and run inference on one month of public ERA5 data.

## Requirements

- Linux (x86_64 or aarch64) with an NVIDIA GPU and a driver for CUDA 12.6 or newer. macOS and
  CPU-only machines are not supported yet, because training needs flash-attn.
- About 1.1 GB of disk space for the dataset, plus space for models and results.

## Install

Clone the repository, install the uv version that WeatherGenerator requires, and install the
dependencies:

```
git clone https://github.com/ecmwf/WeatherGenerator.git
cd WeatherGenerator
./scripts/actions.sh install-uv
./scripts/actions.sh sync
```

`install-uv` installs a uv version that matches `required-version` in `pyproject.toml`; uv
refuses to run the project with a version that does not match. A uv from Homebrew or pip may
shadow the installed one: make sure `~/.local/bin` comes first in your `PATH`.

Run all following commands from the repository root.

On macOS, `anemoi-datasets create` may fail with `CERTIFICATE_VERIFY_FAILED` for
`data.ecmwf.int`, because the system certificate store lacks the HARICA root certificate. Use
the certifi bundle for the download command below:

```
export SSL_CERT_FILE=$(uvx --from certifi python -c "import certifi; print(certifi.where())")
```

## Private config

Paths that differ per machine are set in a private config. By default, WeatherGenerator uses
`private_config.yaml` in the repository root:

- `path_shared_working_dir`: models, results and logs are written here
  (default `shared_working_dir/`).
- `data_paths`: datasets are read from these directories (default `datasets/`).

Relative paths are relative to the directory of the private config. To use other paths, copy
the file, edit it, and set the environment variable `WEATHERGEN_PRIVATE_CONF=<file>`, or pass
`--private-config <file>` to `train` and `inference`. If you change `data_paths`,
replace `datasets/` in the download command below with one of those directories.

## Download the data

Build one month (January 2020) of the public
[ERA5 O96 anemoi dataset](https://www.ecmwf.int/en/about/media-centre/aifs-blog/2025/introducing-anemoi-training-ready-version-era5)
into `datasets/`. This downloads about 1.1 GB.

```bash
uvx --python 3.12 --from "anemoi-datasets[create]>=0.5.50,<0.6" --with aiohttp --with requests \
  anemoi-datasets create datasets/download_configs/era5-o96-2020-01-6h-v8.yaml \
  datasets/aifs-ea-an-oper-0001-mars-o96-1979-2024-1h-v3-with-era51.zarr
```

The output gets the filename that the default ERA5 stream config,
[config/streams/era5_1deg/era5.yml](config/streams/era5_1deg/era5.yml), reads, so the default
configuration finds it. It contains only the January 2020 data described above, not the
period and time step that the filename suggests.

## Train

Train on 2020-01-01 to 2020-01-24 and validate on 2020-01-25 to 2020-01-31:

```bash
uv run train --options \
  embed_orientation=channels \
  train_logging.checkpoint=40 \
  training_config.start_date=2020-01-01T00:00 \
  training_config.end_date=2020-01-24T00:00 \
  validation_config.start_date=2020-01-25T00:00 \
  validation_config.end_date=2020-01-31T00:00 \
  test_config.output.num_samples=4
```

The options:
- `embed_orientation=channels`: needed by the stream embedding, but not set in
  `config/default_config.yml`.
- `train_logging.checkpoint=40`: writes the `<run-id>_latest` checkpoint, which
  `inference --from-run-id` loads, every 40 batches. A mini-epoch on this dataset is shorter
  than the default of 250 batches, so the default would never write it.
- `training_config` and `validation_config`: dates within the downloaded month.
- `test_config.output.num_samples=4`: the number of forecast samples that inference writes.
  It is saved with the run and used by the inference command below.

The run id is printed at the start of training. Checkpoints are written to
`shared_working_dir/models/<run-id>/`, logs to `shared_working_dir/logs/<run-id>/` and
validation output to `shared_working_dir/results/<run-id>/`.

## Inference

```
uv run inference --from-run-id <run-id>
```

This uses the `<run-id>_latest` checkpoint and the validation period of the training run, and
writes four forecast samples. The output is written to
`shared_working_dir/results/<new-run-id>/`.

If a run has no `_latest` checkpoint, choose one of the per-epoch checkpoints:

```
uv run inference --from-run-id <run-id> --mini-epoch <n>
```
