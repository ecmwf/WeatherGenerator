# global_plotting_options

Applied to all runs. Stream-level blocks inside this section allow per-stream overrides
(e.g. colorscale limits). All keys are optional.

## Global image / animation options

| Key | Type | Optional | Default | Description |
|-----|------|----------|---------|-------------|
| `regions` | list[str] | yes | `["global"]` | Regions for which 2D map plots are generated. See [Regions Reference](regions.md). |
| `image_format` | str | yes | `"png"` | File format for all saved images. Options: `"png"`, `"pdf"`, `"svg"`, `"eps"`, `"jpg"`. |
| `animation_format` | str | yes | `"mp4"` | File format for animations. Options: `"mp4"` (full truecolor), `"gif"` (256-color palette, some quality loss). |
| `log_colorbar` | bool | yes | `false` | Use a logarithmic colorscale on 2D map plots. |
| `dpi_val` | int | yes | `300` | DPI for all saved images. |
| `fps` | int | yes | `2` | Frames per second for animations. |
| `n_bins` | int | yes | `50` | Number of bins used in histogram plots. |
| `log_x` | bool | yes | `false` | Log scale on the x-axis of histogram plots. |
| `log_y` | bool | yes | `false` | Log scale on the y-axis of histogram plots. |
| `fig_size` | [float, float] | yes | `null` | Figure size `[width, height]` in inches. For 2D maps only the width is used (default 183 mm, a journal double column; resolution comes from `dpi_val`): the height follows the shape of the mapped region. Histograms use matplotlib's default size when unset; summary line plots use `[8, 10]`. |

## Per-stream appearance options (e.g. ERA5)

Any stream name can appear as a key inside `global_plotting_options` to set stream-specific rendering defaults. Within a stream block, options can additionally be set per channel. Channel keys may be either an exact channel name (e.g. `2t`) or a glob pattern (e.g. `"q_*"`).

| Key | Type | Optional | Default | Description |
|-----|------|----------|---------|-------------|
| `use_datashader` | bool | yes | `false` | Use [datashader](https://datashader.org/) for faster rasterized rendering of dense scatter plots. Falls back to matplotlib scatter if not installed. |
| `marker_size` | float | yes | stream-dependent | Base scatter-plot marker size (matplotlib `s` units, pt^2). Stream defaults: ERA5 -> 2.5, IMERG -> 0.25, CERRA -> 0.1, others -> 0.5. |
| `scale_marker_size` | bool | yes | `false` | Scale marker size by `1/cos^2(lat)` to compensate for clustering at high latitudes. |
| `marker` | str | yes | `"o"` | Matplotlib marker style. Common values: `"o"`, `"s"`, `"."`, `"^"`, `","`. |
| `alpha` | float | yes | - | Marker alpha (transparency), `0.0`-`1.0`. |
| `colormap` | str | yes | `"coolwarm"` | Matplotlib colormap name for 2D maps. |
| `colors` | list[str] | yes | - | Explicit list of colors used to build a discrete `ListedColormap`. |
| `levels` | list[float] | yes | - | Explicit colorscale boundary values. When set, `BoundaryNorm` is applied and `vmin`/`vmax` are ignored. |
| `colorbar_scale` | str | yes | `"linear"` | Colorbar scaling: `"linear"`, `"log"`, or `"symlog"`. |
| `colorbar_label` | str | yes | channel name | Text under the colorbar (units are appended when the data has them). |
| `map_projection` | str | yes | `"auto"` | Projection of regional and limited-area maps: `"auto"` (see [Map layout](#map-layout)), `"latlon"` (plain latitude / longitude) or `"conformal"` (Lambert conformal / Mercator centred on the data). Global maps always use Robinson. Applies to the stream's score maps too. |
| `add_healpix_grid` | bool | yes | `false` | Overlay a HEALPix grid on map plots. |
| `healpix_nside` | int | yes | `4` | HEALPix `nside` controlling grid resolution. |
| `healpix_color` | str | yes | `"black"` | Colour of the HEALPix grid lines. |
| `healpix_linewidth` | float | yes | `0.2` | Width of the HEALPix grid lines in points. |
| `healpix_linestyle` | str | yes | `"-"` | Line style of the HEALPix grid lines. |
| `healpix_step` | int | yes | `64` | Number of interpolation points per pixel boundary edge. |

Additional keys under a stream (or per-channel block) are forwarded to [matplotlib.axes.Axes.scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html).

## Per-channel colorscale limits (e.g. 2t)

| Key | Type | Optional | Default | Description |
|-----|------|----------|---------|-------------|
| `vmin` | float | yes | - | Minimum value of the colorscale. |
| `vmax` | float | yes | - | Maximum value of the colorscale. |

## Map layout

Each map is framed on its own data, and the figure takes the map's shape:

- Global maps use the Robinson projection.
- Regions with a box of their own keep their projection: latitude / longitude for `europe`,
  `belgium`, `arome`, `icon`, ... and for the bands `nhem`, `shem`, `tropics` (which get wide
  figures, up to 6:1), stereographic for `arctic`.
- Limited-area data plotted without a regional box (e.g. CERRA for the `global` region) is
  drawn in a conformal projection centred on it: Lambert conformal at mid and high latitudes
  (CERRA's own kind of projection), Mercator near the equator. This gives a compact map
  instead of a wide latitude / longitude strip.
- `map_projection: "latlon"` or `"conformal"` on a stream forces either choice, e.g. CERRA
  cropped to `europe` in Lambert conformal:

  ```yaml
  global_plotting_options:
    CERRA:
      map_projection: "conformal"
  ```
- Marker sizes grow with the zoom, so dense grids form a continuous field.

The maps follow a journal (Nature-style) layout: Helvetica-like sans-serif type at 7-8 pt
(`font_type` / `font_size` override it), hairline coastlines and, on regional maps, country
borders, a faint graticule labelled on regional maps, a slim colorbar with arrows for values
beyond its range, and a left-aligned title.

## Score maps

Score maps (`score_plots: [score_map]`) are coloured by kind of metric; where a metric has a good
and a bad direction, dark red always means worse:

| Metrics | Colormap | Colour range |
|---------|----------|--------------|
| errors: `rmse`, `mae`, `mse`, `l1`, `l2`, `vrmse`, `crps`, `rps`, `seeps` | `YlOrRd` | from 0 to the largest value |
| skill: `acc`, `ets`, `pss`, `nse`, `rpss`, `psnr` | `YlOrRd_r` | data range |
| signed / ratios: `bias` (0), `fbi`, `ssr`, `grad_amplitude` (1) | `RdBu_r` | symmetric around the reference value |
| others (`spread`, activities, ...) | `viridis` | data range |

The range is shared by all forecast steps of a run and stream. Everything can be changed per
stream under `score_maps`, with the same keys as the other maps (`colormap`, `vmin`, `vmax`,
`colors`, `levels`, `colorbar_scale`, `colorbar_label`, ...). Plain keys apply to every score map
of the stream; a block named after a metric to that metric; inside it, a block named after a
channel (or a glob pattern such as `"q_*"`) to that channel only. The more specific entry wins.

```yaml
global_plotting_options:
  ERA5:
    score_maps:
      colormap: "magma_r"      # every score map of ERA5
      rmse:
        vmax: 5                # rmse, all channels
        2t: {vmin: 0, vmax: 3} # rmse of 2t
      bias:
        colormap: "PuOr_r"
```

## Example

```yaml
global_plotting_options:
  regions: ["global", "europe"]
  image_format: "png"
  animation_format: "mp4"
  log_colorbar: false
  dpi_val: 300
  fps: 2
  n_bins: 50
  log_x: false
  log_y: false
  ERA5:
    use_datashader: false
    marker_size: 2.0
    scale_marker_size: true
    marker: "o"
    alpha: 0.5
    colormap: "coolwarm"
    add_healpix_grid: false
    healpix_nside: 4
    healpix_color: "black"
    healpix_linewidth: 0.2
    healpix_linestyle: "-"
    healpix_step: 64
    2t:
      vmin: 250
      vmax: 300
      colormap: "RdBu_r"
    10u:
      vmin: -40
      vmax: 40
```
