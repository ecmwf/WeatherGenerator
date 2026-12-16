# Latent hindcasts from sdnbfpve

How the raw latents in `/ec/weathergen/latents/sdnbfpve-v1-raw` were made, and how to make more.
The dataset itself is described in the `README.md` there.

## What you need

- This branch, installed in an aarch64 venv on ag. Point the launcher at it with `VENV=...`
  (the default is the producer's venv).
- `WeatherGenerator-private/hpc/hpc2020/config/paths.yml` next to the checkout; the launcher
  stops without it.
  - `path_shared_working_dir` must contain `models/sdnbfpve/` with `sdnbfpve_latest.chkpt` and
    `model_sdnbfpve_latest.json`, copied or linked from
    `/ec/res4/scratch/ecm8774/weathergen/shared_work/models/sdnbfpve/` (the `.optim` file is not
    needed). Runs are written to its `results/`; set `RESULTS_ROOT` to that directory.
  - `data_paths` must reach the inputs. The archive was made with
    `/lus/h2tcws01/project/weathergen/preprint_data_symlinks/`, `/home/mlx/ai-ml/datasets`
    (analysis and ERA5 stores), `/lus/h2resw01/fws4/lb/project/ai-ml/observations/v1` and
    `/ec/weathergen/`.
- An ag account with qos `ng`.

## One task

```
sbatch --export=ALL,FIRST_SOURCE_START=2023-01-01T00:00,RUN_TAG=sdnbraw --array=0-3 \
    scripts/inference_sdnbfpve_latents_ag.sbatch
```

from the WeatherGenerator root. Task i covers the 48 h from `FIRST_SOURCE_START + 48 h * i`: 8
initialisations 6 h apart, 41 latent states each. It takes one node (4 GPUs) for about 30 minutes
and writes 4 zips, about 30.7 GB, to `$RESULTS_ROOT/lat<YYYYMMDD>t<HHMM><RUN_TAG>`. An existing
run is never overwritten.

Settings must be passed with `--export=ALL,...` (the ECMWF sbatch wrapper adds its own
`--export`). Everything else in your environment goes to the job too, so unset `TASK_OFFSET`,
`STREAMS_DIR` and `PHYSICAL_STREAMS` unless you mean them.

## Inputs

- `RUN_TAG=sdnbraw`: the checkpoint's own streams. Used for 2016 to 2023.
- `RUN_TAG=sdnbrt` with `STREAMS_DIR=$PWD/scripts/latents/streams_rt`: the real-time inputs
  (see `streams_rt/README.md`). Used for 2024; possible up to 2025-07-31, where the analysis
  store ends.

## A whole period

`submit_chunks.sh` submits a range of tasks in chunks under the submit limit and retries until
Slurm takes them. The archive was made with:

| runs | FIRST_SOURCE_START | tag | tasks |
|---|---|---|---|
| 2016-01-02 .. 2021-06-22 | 2016-01-02T00:00 | sdnbraw | 0-999 |
| 2021-06-24 .. 2022-12-30 | 2021-06-24T00:00 | sdnbraw | 0-277 |
| 2023-01-01 .. 2023-12-31 | 2023-01-01T00:00 | sdnbraw | 0-182 |
| 2024-01-01 .. 2024-12-30 | 2024-01-01T00:00 | sdnbrt | 0-182 |

The second row continues the first (array indices stop at 999). About 8 nodes ran at once,
which is about 16 runs an hour.

On ac, `move_worker.sbatch` moves finished runs to the archive (submit it from the
WeatherGenerator root, two or three at once). `move_raw.py` copies a run to
`DEST_ROOT/<YYYY>/<run>/`, checks the copy by SHA-256 and the latent steps of every init, writes
`MANIFEST.json`, and only then deletes the scratch copy. Without its first line (the ruff
`noqa`), `move_raw.py` is the file that moved the archived runs, whose SHA-256 is the
`mover_sha256` in their manifests (where `inputs` says `production/streams_rt`, that is
`streams_rt` here).

## Reruns

Reruns are not bit-identical (GPU nondeterminism): the difference is about 1.6e-3 of a
channel's std at state 0, rising to about 1e-2 at state 40.
