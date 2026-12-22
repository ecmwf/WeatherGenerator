# Fast Evaluation Config Reference

Find all configuration options accepted by `uv run evaluate --config <your_config.yml>` below.
A working template to copy and edit can be found in `config/evaluate/eval_config.yml`.

<pre style="
    max-width:100%;
    overflow-x:auto;
    white-space:pre-wrap;
    word-break:break-word;
    background-color: #F8F8F8;
    padding-left:10px;
    padding-right:10px">

max_workers: ...          # optional top-level cap on parallelism 
                          <a href="../config/top-level/">Top-Level Keys</a>

distributed:              # optional - evaluate in chunks, on one node or over MPI
                          <a href="../parallelisation/chunking/">Chunked Evaluation</a>
  ...

global_plotting_options:  # optional - applied to all runs/streams
                          <a href="../config/global-plotting-options/">Global Plotting Options</a>
  ...

evaluation:               # required - scoring and summary plot settings 
                          <a href="../config/evaluation/">Evaluation</a>
  metrics: [...]          <a href="../config/metrics/">Metrics Reference</a>
  regions: [...]          <a href="../config/regions/">Regions Reference</a>
  ...

default_streams:          # optional - stream config used when
                          # run_id does not specify its own streams
                          <a href="../config/runs-and-streams/">default_streams, run_ids, and stream blocks</a> 
  ERA5:                  
    channels: [...]
    evaluation: ...
    plotting: ...
  CERRA:
    ...

run_ids:                  # required - one entry per run to evaluate
  <run_id>:
    label: "..."
    results_base_dir: "..."
    # streams: optional; if absent, default_streams is used
  ...

</pre>

Further configuration options:

- [Score caching (JSON files)](config/score-caching.md)
- [CSV format for pre-computed scores](config/csv-format.md)
- [CLI overrides](config/cli-overrides.md)
- [Parallelisation](parallelisation.md)
