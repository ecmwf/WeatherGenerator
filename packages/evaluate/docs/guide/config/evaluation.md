# Evaluation

Controls what to compute and how to visualize summary scores.

```yaml
evaluation:
  metrics: ["rmse", "mae"]
  regions: ["global", "nhem"]
  score_plots: [metric_plots, ratio]
  summary_dir: "./plots/"
  plot_ensemble: "members"
  print_summary: false
  log_scale: false
  add_grid: false
  baseline: "my_run_id"
  # agg_dims: ["ipoint"]
```

| Key | Type | Optional | Default | Description |
|-----|------|----------|---------|-------------|
| `metrics` | list | no | - | Metrics to compute. Each item is either a metric name string or a single-key dict `{name: {param: value}}`. See [Metrics Reference](metrics.md). |
| `regions` | list[str] | yes | `["global"]` | Regions over which scores are computed, for the streams that do not set their own `regions`. See [Regions Reference](regions.md). |
| `summary_dir` | str | yes | `<repo_root>/plots/` | Output directory for summary plots. |
| `score_plots` | list[str] | yes | `[]` | Score visualizations to produce. See values below. |
| `baseline` | str | yes | - | `run_id` used as reference for ratio and improvement calculations. |
| `plot_ensemble` | str\|bool | yes | `false` | Ensemble spread style: `false`, `"std"`, `"minmax"`, or `"members"`. |
| `print_summary` | bool | yes | `false` | Print score values to stdout. |
| `log_scale` | bool | yes | `false` | Logarithmic y-axis on summary line plots. |
| `add_grid` | bool | yes | `false` | Add background grid to summary line plots. |
| `agg_dims` | str\|list[str] | yes | `"ipoint"` | Advanced aggregation dims. Supported: `"ipoint"`, `"sample"`, `"forecast_step"`, `"ensemble"`. |

## `score_plots` values

Most of these plots show all the runs of the config in the same figure. Only the score maps and
their animations are drawn separately for each run.

| Value | Produces | Runs in a figure | One figure per |
|-------|----------|------------------|----------------|
| `metric_plots` | Score vs lead time. `psd`, `qq_analysis` and `rank_histogram` have a figure of their own, see below. | All, one line per run | metric, region, stream, channel |
| `ratio` | Scores relative to `baseline`, for every channel. | All, one line per run except the baseline | metric, region, stream, forecast step |
| `heatmap` | Heat maps over lead time and channel. | All, one panel per run | metric, region, stream |
| `scorecard` | Score-card summaries, compared with `baseline`. | All, one column per run except the baseline | metric, region, stream |
| `bar` | Bar plots of the scores, compared with `baseline`. | All, one panel per run except the baseline | metric, region, stream |
| `init_hour` | Score vs initialization hour (gridded zarr streams only). | All, one line per run | metric, region, stream, channel, forecast step |
| `score_map` | 2D spatial maps of the score (gridded zarr streams only). | **One** | run, metric, region, stream, channel, forecast step |
| `score_animation` | Animations from score maps. | **One** | run, metric, region, stream, channel |

With `metric_plots`, these metrics are drawn in their own form. They are left out of every other
score plot.

| Metric | Produces | Runs in a figure | One figure per |
|--------|----------|------------------|----------------|
| `psd` | Power spectra of the prediction and the target. | All, one set of spectra per run | region, stream, channel, forecast step |
| `qq_analysis` | Q-Q plot. | All, one curve per run | region, stream, channel, forecast step |
| `rank_histogram` | Rank histogram. | All, one histogram per run | region, stream, channel, forecast step |

The maps, histograms and time series of the data are set per stream, see
[data_plots entries](runs-and-streams.md#data_plots-entries).

### When a run is missing from a figure

A run is left out of a figure when it has no valid scores for it, for example because it was not
scored on that region or does not have that channel. The file name lists the runs in the figure.

- If only one run is left, `scorecard` draws nothing, and `ratio` and `bar` show the scores
  themselves. The `ratio` files are then named `scores_...` instead of `ratio_plot_...`.
- If the `baseline` is the run left out, or is not set, the first run in the figure is the reference.

## Output folders

The summary plots go to a folder named after the runs of the config, joined by `_`:

```text
<summary_dir>/<run_id>_<run_id>.../
    line_plots/<metric>/<region>/
    ratio_plots/<metric>/<region>/
    heat_maps/<metric>/<region>/
    score_cards/<metric>/<region>/
    bar_plots/<metric>/<region>/
    psd/<region>/
    qq_analysis/<region>/
    rank_histogram/<region>/
    score_by_init_hour/
    timeseries/
```

The maps, histograms and score maps of a single run are written under the `runplot_base_dir` of
that run, with the run id in the file names:

```text
<runplot_base_dir>/plots/<stream>/
    maps/
    histograms/
    score_maps/
```

## Deprecated flags

Deprecated boolean flags are still read if `score_plots` is absent (with warnings):

- `summary_plots` -> `metric_plots`
- `ratio_plots` -> `ratio`
- `heat_maps` -> `heatmap`
- `score_cards` -> `scorecard`
- `bar_plots` -> `bar`
- `plot_score_maps` -> `score_map`
- `plot_score_animations` -> `score_animation`
- `plot_score_init_time_series` / `plot_score_init_timeseries` -> `init_hour`
