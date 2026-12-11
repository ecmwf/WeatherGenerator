```
# Make sure you have a recent version of gcc in your environment
# Make sure your python includes cpython (if you do not use uv's python)

# install uv 
# Suggested solution for HPC systems:
%>curl -LsSf https://astral.sh/uv/install.sh | sh
 
# git clone / fork WeatherGenerator repo
%>cd WeatherGenerator
%>./scripts/actions.sh sync
 
 
%>uv run train
```

# Inference with data from the JSC data catalog

The datasets listed in the [JSC data catalog](https://esm-data.fz-juelich.de/catalog/gui/v1/stac-browser/)
can be read directly over HTTPS, without downloading them first. Datasets that are not in
any of `data_paths` are read from `data_url`, the base URL of the catalog's datasets.

1. Put the checkpoint and the model config of the trained run in
   `<path_shared_working_dir>/models/<run_id>/`, where `path_shared_working_dir` is set in
   your private config. For run `mz7oyrr5`:
    ```
    <path_shared_working_dir>/models/mz7oyrr5/mz7oyrr5_latest.chkpt
    <path_shared_working_dir>/models/mz7oyrr5/model_mz7oyrr5_latest.json
    ```
2. Run inference for one sample with one forecast step (+6h) from 2023-03-01, from the root
   of the repository:
    ```bash
    WEATHERGEN_PRIVATE_CONF=/path/to/private_config.yaml uv run inference \
      --from-run-id mz7oyrr5 \
      --options \
      data_url=https://esm-data.fz-juelich.de/datasets/v1 \
      general.multiprocessing_method=spawn \
      data_loading.num_workers=1 \
      'streams.METOP_ABC_IASI.filenames=[observations-ea-ofb-0001-2007-2021-metop-a-iasi-radiances-v1.zarr,observations-ea-ofb-0001-2019-2023-metop-c-iasi-radiances-v1.zarr]' \
      test_config.samples_per_mini_epoch=1 \
      test_config.start_date=2023-03-01T00:00 \
      test_config.end_date=2023-03-02T00:00 \
      test_config.forecast.num_steps=1 \
      test_config.output.num_samples=1
    ```
   The forecast is written to `<path_shared_working_dir>/results/<new run_id>/`.

The options:
- `general.multiprocessing_method=spawn`: the HTTP sessions of datasets opened in the main
  process cannot be used in forked data loader workers. Spawned workers open their own.
- `data_loading.num_workers=1`: the samples are split over the data loader workers, so with
  more workers than samples none is loaded.
- `streams.METOP_ABC_IASI.filenames`: the Metop-B IASI dataset of run `mz7oyrr5` is not in the
  catalog, so it is left out. Choose dates covered by the other IASI datasets (Metop-A until
  2021, Metop-C from 2019-12 to 2023-05), else the IASI input is missing.
- `test_config`: change it for other dates or more forecast steps. Downloading the data of one
  sample takes about 2 minutes.
