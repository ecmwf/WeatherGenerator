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
can be read directly over HTTPS, without downloading them first. Dataset filenames are
looked up in `data_paths`, which can contain URLs as well as local directories.

1. Put the checkpoint and the model config of the trained run in
   `<path_shared_working_dir>/models/<run_id>/`, where `path_shared_working_dir` is set in
   your private config. For run `mz7oyrr5`:
    ```
    <path_shared_working_dir>/models/mz7oyrr5/mz7oyrr5_latest.chkpt
    <path_shared_working_dir>/models/mz7oyrr5/model_mz7oyrr5_latest.json
    ```
2. Run inference from the root of the repository, with
   [config/config_stac_catalog.yml](config/config_stac_catalog.yml) to read the data from the
   catalog and [config/config_inference_test.yml](config/config_inference_test.yml) to forecast
   a single sample:
    ```bash
    WEATHERGEN_PRIVATE_CONF=/path/to/private_config.yaml uv run inference \
      --from-run-id mz7oyrr5 \
      --config config/config_stac_catalog.yml config/config_inference_test.yml
    ```
   The forecast is written to `<path_shared_working_dir>/results/<new run_id>/`.

`config/config_inference_test.yml` runs one sample with a single forecast step (+6h) from
2023-03-01. Change `test_config` for other dates or more forecast steps. Note that:
- Downloading the data of one sample takes about 2 minutes.
- The Metop-B IASI dataset of run `mz7oyrr5` is not in the catalog, so it is left out.
  Choose dates covered by the other IASI datasets (Metop-A until 2021, Metop-C from
  2019-12 to 2023-05), else the IASI input is missing.
