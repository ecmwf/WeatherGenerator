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

```text
1. score      one task per chunk          ->  merge  ->  write the JSON score files
2. ranges     colour ranges of the maps, per chunk (only when step 1 did not provide them)
3. plot       one task per chunk          ->  merge the time series and histograms
4. score maps one task per scoring chunk  (only with the score_map option)
5. videos     one task, from the images on disk

then, once for all runs and streams: summary plots and MLflow upload
```

Two consequences:

- The maps of all chunks share the same colour ranges, those of the whole stream.
- The score files of a stream are written once, after all its scoring chunks. A run that stops
  before that point leaves no partial scores and starts that stream again.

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

## What is exact after merging

Cutting the **forecast steps** changes no result.

Cutting the **samples** leaves these unchanged:

- the scores in the JSON files and all plots made from them, except for `psd`: they are kept per
  sample. The `psd` score is one value per chunk, given to every sample of the chunk.
- the time series and the histograms across samples, which are merged from per-sample statistics.

The other results are averages over the samples. Each chunk computes its own average, and the
chunks are averaged with their sample counts as weights:

| Result | After cutting the samples |
|--------|---------------------------|
| PSD spectra | exact |
| Q-Q quantiles | exact |
| Rank histogram | exact |
| Score maps and scores by init hour of `rmse` and of plain means (`mae`, `mse`, `bias`, ...) | exact |
| Score maps and scores by init hour of ratio and correlation scores (`fbi`, `acc`, `froct`, `troct`, ...) | approximate |

"Exact" means equal to the serial result up to rounding.

The log then contains, for every metric that has such results, including the exact ones:

```text
rmse: the curves of 2 sample chunks of a window were merged: means over the samples averaged
with the sample counts as weights (exact for means and rmse; approximate for ratio or
correlation scores).
```

If you need exact score maps of `fbi` or `acc`, keep `chunks.sample: all` and cut the forecast
steps instead.

!!! note
    With `score_map`, cutting the samples repeats work: the maps of a window of steps are drawn
    once per chunk of samples, over the same files.
