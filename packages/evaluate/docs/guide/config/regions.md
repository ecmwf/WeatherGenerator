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

There are three places to set `regions`. Two of them are general settings, one for the scores and
one for the plots of the data. The third belongs to a single stream and is used for both.

| Setting | Applies to | Used for |
|---------|------------|----------|
| `evaluation.regions` | all streams | scores, and the plots made from them (line plots, score maps, ...) |
| `global_plotting_options.regions` | all streams | plots of the data: maps, histograms and time series |
| `regions` in a stream block | that stream | both |

If a stream has its own `regions` and the general setting is there too, only one of them is used.
The lists are not combined.

- **For the scores, the stream wins.** `evaluation.regions` is only used for streams without their
  own `regions`.
- **For the plots of the data, the general setting wins.** The `regions` of the stream are only used
  when `global_plotting_options.regions` is not set.

When neither is set, the region is `global`.

### Example

```yaml
global_plotting_options:
  regions: ["global"]

evaluation:
  regions: ["nhem", "tropics"]

default_streams:
  ERA5:
    channels: ["2t"]        # no regions of its own
  CERRA:
    regions: ["europe"]
```

| Stream | Scores | Maps, histograms and time series |
|--------|--------|----------------------------------|
| `ERA5` | `nhem`, `tropics` | `global` |
| `CERRA` | `europe` | `global` |

To get the maps of `CERRA` over Europe, remove `regions` from `global_plotting_options`. The maps of
`ERA5` stay `global`, the default.
