# Chunked evaluation

A chunked run cuts every (run, stream) into windows of samples and forecast steps. Each window is
loaded, scored and plotted on its own, and the results are merged. The memory needed depends on
the size of the window and not on the length of the evaluation.

## Configuration

```yaml
distributed:
  enabled: true
  workers: 1
  chunks:
    forecast_step: 10
    sample: all
```

| Key | Type | Optional | Default | Description |
|-----|------|----------|---------|-------------|
| `enabled` | str\|bool | yes | `false` for `evaluate`, `auto` for `evaluate-mpi` | `true` cuts the streams into chunks, `false` does not. `auto` means `true` in an MPI run with more than one rank and `false` otherwise. |
| `workers` | int | yes | `1` | Chunks processed at the same time by `evaluate`, each in its own process. Not used by an MPI run, where the number of ranks sets it. |
| `chunks.forecast_step` | int\|str | yes | `"all"` | Forecast steps per chunk, or `"all"` for one chunk. |
| `chunks.sample` | int\|str | yes | `"all"` | Samples per chunk, or `"all"` for one chunk. |

The same can be set from the command line:

```bash
uv run evaluate --config myconfig.yml \
  --options distributed.enabled=true distributed.chunks.forecast_step=10
```

With `enabled: true` and both windows left at `"all"`, every stream is one chunk: the run gives
the same results as the serial mode and saves no memory.

### How the windows are cut

The windows are consecutive slices of the sorted samples and forecast steps selected in the
stream's config. With 40 forecast steps, 100 samples and

```yaml
chunks: {forecast_step: 10, sample: 50}
```

a stream is scored in 4 x 2 = 8 chunks. The `plotting` block has its own selection of samples and
steps, and is cut with the same window sizes.

`chunks.forecast_step` counts the forecast steps of the zarr output, as the `forecast_step` of
the [stream block](../config/runs-and-streams.md#evaluation-sub-block) does. A step holding
several valid times is never split.

Only runs that read model output are cut: the types `zarr` and `anemoi-target`. The types `json`,
`csv`, `merge` and `jsonmerge` are processed whole, a stream at a time.

## What happens to a stream

Each stream goes through the steps below, in this order. A step starts when all the chunks of the
previous one are finished. Within a step the chunks do not depend on each other, so several can be
processed at the same time.

1. **Compute the scores.** Each chunk loads its samples and forecast steps and computes their scores.
   When all the chunks are done, their scores are put together and written to the JSON score files.
2. **Find the colour ranges.** All the maps of a channel must use the same colours, whichever chunk
   draws them. The minimum and maximum over all the chunks are therefore needed before drawing. They
   are usually known from step 1. If not, for example because the scores were already in the cache,
   the data to plot is read once more to find them.
3. **Draw the maps and histograms.** Each chunk draws the figures of its own samples and forecast
   steps. For the time series and the histograms across samples, which need all the chunks, it only
   computes its part, and the parts are then put together.
4. **Draw the score maps**, if `score_map` is in `score_plots`. They are made from the scores of
   step 1.
5. **Draw the source maps and make the videos**, if any are requested. There is one source per sample,
   whatever the forecast steps, so it is not cut into chunks. The videos are made from the images
   already saved.

When all the streams of all the runs are finished, the figures that compare the runs are drawn: line
plots, heat maps, score cards, time series, ... With `--push-metrics`, the scores are uploaded to
MLflow just before.

### Example

A stream with 40 forecast steps and 100 samples to score, and 2 samples to plot at every step, with

```yaml
chunks: {forecast_step: 10, sample: 50}
```

| Step | Chunks |
|------|--------|
| 1. Scores | 8: 4 windows of forecast steps x 2 windows of samples |
| 2. Colour ranges | none, they are known from step 1 |
| 3. Maps and histograms | 4: 4 windows of forecast steps x 1 window with the 2 samples |
| 4. Score maps | 8, as in step 1 |
| 5. Source maps and videos | not cut |

### If the run stops early

The score files of a stream are written at the end of step 1. If the run stops before that, the
scores of that stream are lost and are computed again the next time. If it stops later, they are
read from the [cache](../config/score-caching.md), unless `score_map` or `init_hour` is requested:
these need the data, so the scores are computed again.

## Choosing the window sizes

- **Cut the forecast steps first.** Merging them is a concatenation, so every score and plot is
  the same as in a serial run. Cut the samples only if one window of steps is still too large.
- **Use windows of several steps**, not of one, with `froct` and `troct`. These need the next
  step too, so each chunk loads one step more than it scores. With one-step windows almost every
  step is loaded twice.
- **Keep the `plotting` samples few.** The colour ranges come from the plotting samples, so
  scoring chunks load them as well when the stream is plotted.
- **Do not cut finer than you need** when the chunks run one after the other. Each chunk adds a
  fixed cost, and small chunks leave CPUs idle.

### Several chunks at a time

`workers` processes several chunks in parallel in one job. Each of them has its own pool of up to
`max_workers` workers, so the two multiply. Keep

```text
workers x max_workers <= CPUs of the job
```

For example, on 32 CPUs:

```yaml
max_workers: 8
distributed:
  enabled: true
  workers: 4
  chunks:
    forecast_step: 5
```

The memory needed grows with `workers`. With `workers: 1` the chunks of a run share one reader,
so the metadata of the zarr store is read once; with more, each chunk reads it again.

## Does cutting change the results?

**Cutting the forecast steps never changes the results.** You get the same scores and the same plots
as without chunks.

**Cutting the samples changes only two things:** the score maps and init-hour plots of some metrics,
and the number stored as the `psd` score. Everything else is the same as without chunks, up to
rounding.

| Output | If you cut the samples |
|--------|------------------------|
| Scores of all metrics but `psd`, and their line plots, ratio plots, heat maps, score cards and bar plots | same |
| Spectra in the `psd` plots | same |
| Q-Q plots and rank histograms | same |
| Maps, histograms and time series of the data | same |
| Score maps and init-hour plots of `rmse`, `mae`, `mse`, `bias` | same |
| Score maps and init-hour plots of ratio and correlation scores, e.g. `fbi`, `acc`, `froct`, `troct` | **slightly different** |
| `psd` score: the number in the JSON files and in MLflow | **different** |

### Why most scores do not change

A score such as `rmse` is computed for each sample on its own. It does not matter which chunk the
sample is in.

### Why the psd score changes

`psd` gives two things, a plot and a number:

- **The plot** shows the spectra averaged over all the samples. The averages of the chunks are
  combined into the average over all the samples, so the plot does not change.
- **The number**, the `psd` score, measures how far the average spectrum of the prediction is from
  the one of the target. It is not computed for each sample, but once from the average spectra.
  Without chunks, that is the average over all the samples. With chunks, each chunk uses the average
  over its own samples only, and gets its own number.

For example, with 100 samples:

| `chunks.sample` | `psd` score, for each channel and forecast step |
|-----------------|-------------------------------------------------|
| `all` | one number, from the average spectra of the 100 samples |
| `50` | two numbers: one from samples 0 to 49, one from samples 50 to 99 |

The JSON file has one entry per sample, so the number of a chunk is repeated for all its samples.

Compare the `psd` scores of two runs only if both were made with the same `chunks.sample`.

### Why some score maps change

A score map shows, at each point, the score over all the samples. With chunks, each chunk makes its
own map and the maps are averaged, giving more weight to the chunks with more samples. For `rmse`,
`mae`, `mse` and `bias` this gives the same map as using all the samples at once. For scores that are
a ratio or a correlation it does not: the average of two ratios is not the ratio of the totals. The
init-hour plots work in the same way.

The log contains a line like this one for every metric combined in this way, also when the result is
the same as without chunks:

```text
rmse: the curves of 2 sample chunks of a window were merged: means over the samples averaged
with the sample counts as weights (exact for means and rmse; approximate for ratio or
correlation scores).
```

To avoid both differences, keep `chunks.sample: all` and cut only the forecast steps.

!!! note
    With `score_map`, cutting the samples repeats work: the maps of a window of steps are drawn
    once per chunk of samples, over the same files.
