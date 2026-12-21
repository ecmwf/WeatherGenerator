# Regions Reference

Predefined bounding boxes `(lat_min, lat_max, lon_min, lon_max)`:

| Name | Lat range | Lon range | Notes |
|------|-----------|-----------|-------|
| `global` | -90 to 90 | -180 to 180 | Robinson projection for maps |
| `nhem` | 0 to 90 | -180 to 180 | Northern Hemisphere |
| `shem` | -90 to 0 | -180 to 180 | Southern Hemisphere |
| `tropics` | -30 to 30 | -180 to 180 | Tropical belt |
| `europe` | 35 to 70 | -10 to 40 | |
| `belgium` | 49 to 52 | 2 to 7 | |
| `arctic` | 50 to 90 | -180 to 180 | Stereographic projection for maps |
| `uwc-west` | 39 to 63 | -26 to 41 | UWC-West domain |
| `arome` | 37 to 56 | -12 to 16 | AROME domain |
| `icon` | 42 to 51 | -1 to 18 | ICON domain |

## Where to set the regions

`regions` can be set in three places of the config file. The examples below use the same two streams,
`ERA5` and `CERRA`, and show what each place does.

Two kinds of output have regions:

- **Scores**, and every plot made from them: line plots, heat maps, score maps, ...
- **Data plots**: the maps, histograms and time series of the prediction and the target.

### 1. In `evaluation`: the scores of all streams

```yaml
evaluation:
  metrics: ["rmse"]
  regions: ["nhem", "tropics"]

default_streams:
  ERA5:
    channels: ["2t"]
  CERRA:
    channels: ["t_850"]
```

Both streams are scored on `nhem` and on `tropics`. The data plots do not use this setting, so they
are drawn on the default region, `global`.

| Stream | Scores | Data plots |
|--------|--------|------------|
| `ERA5` | `nhem`, `tropics` | `global` |
| `CERRA` | `nhem`, `tropics` | `global` |

### 2. In `global_plotting_options`: the data plots of all streams

```yaml
global_plotting_options:
  regions: ["europe"]

evaluation:
  metrics: ["rmse"]

default_streams:
  ERA5:
    channels: ["2t"]
  CERRA:
    channels: ["t_850"]
```

The maps, histograms and time series of both streams are drawn on `europe`. The scores do not use
this setting, so they are computed on the default region, `global`.

| Stream | Scores | Data plots |
|--------|--------|------------|
| `ERA5` | `global` | `europe` |
| `CERRA` | `global` | `europe` |

### 3. In a stream: the scores and the data plots of that stream

```yaml
evaluation:
  metrics: ["rmse"]

default_streams:
  ERA5:
    channels: ["2t"]
  CERRA:
    channels: ["t_850"]
    regions: ["europe"]
```

`CERRA` is scored and plotted on `europe`. `ERA5` has no `regions`, so it uses the default, `global`,
for both.

| Stream | Scores | Data plots |
|--------|--------|------------|
| `ERA5` | `global` | `global` |
| `CERRA` | `europe` | `europe` |

### Setting more than one

When a stream has its own `regions` and a general setting is there too, only one list is used. They
are not combined.

- **Scores:** the `regions` of the stream replace `evaluation.regions`.
- **Data plots:** `global_plotting_options.regions` replaces the `regions` of the stream.

For example, if you add `regions: ["europe"]` to `CERRA` in example 1, `CERRA` is scored on `europe`
only, and `ERA5` still on `nhem` and `tropics`. If you add `regions: ["global"]` to
`global_plotting_options` in example 3, the data plots of `CERRA` are drawn on `global` and no longer
on `europe`.
