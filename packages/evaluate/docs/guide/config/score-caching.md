# Score Caching (JSON files)

Scores are cached to avoid recomputing on every run.

Path pattern:

```text
<metrics_dir>/<run_id>_<stream>_<region>_<metric>_chkpt<epoch:05d>.json
```

`metrics_dir` resolution order:

1. `run_ids.<id>.metrics_dir`
2. `run_ids.<id>.metrics_base_dir / "evaluation"`
3. `run_ids.<id>.results_base_dir / "evaluation"`
4. Platform-specific shared path from private config

If JSON exists for a requested combination, cached scores are loaded.

The files also hold what the figures of some metrics need: the scores by init hour, the PSD
spectra, the Q-Q quantiles and the rank histogram. Score maps are not stored. When `score_map` or
`init_hour` is requested, the data is loaded and the scores are computed again.

A [chunked or MPI run](../parallelisation.md) writes the same files, once per stream, after all
its scoring chunks are merged.

## Cache invalidation

Automatic recomputation when these change:

- `regrid`
- `ensemble`
- `rank`
- `agg_dims`

Partial recomputation (missing values only) when these change:

- `derived_channels`
- `forecast_steps`
- `channels`
- `sample`

Manual cache invalidation is still required for other changes, e.g.:

- Climatology files
- Underlying Zarr data changes without forecast-step changes
- Score files written before the sub-step labels of `forecast_step` were fixed (they are
  recomputed only when the requested labels are missing from the file)
- Score files written with `regrid` before the latitudes of the regridded data were fixed
  ([#3181](https://github.com/ecmwf/WeatherGenerator/issues/3181))
