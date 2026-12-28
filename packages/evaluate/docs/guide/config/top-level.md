# Top-Level Keys

| Key | Type | Optional | Default | Description |
|-----|------|----------|---------|-------------|
| `max_workers` | int | yes | `36` | Hard cap on the parallel workers of one process, used for I/O, scoring, and plotting. Applied to every run that does not set its own. The number of workers is the number of CPUs found, up to this cap. See [Number of workers](../parallelisation.md#number-of-workers). |
| `distributed` | dict | yes | - | Evaluates every stream in chunks of samples and forecast steps, in one process or over MPI. See [Chunked evaluation](../parallelisation/chunking.md). |
| `private_paths` | dict | yes | - | HPC-specific private path overrides. Advanced option - only needed on certain clusters. See platform config docs. |
