# Parallelisation

FastEval can run in three ways. They use the same config file and write the same kinds of
scores and plots; they differ in how the work is split.

| Mode | Command | How the work is split | Use it for |
|------|---------|-----------------------|------------|
| Serial (default) | `uv run evaluate` | One (run, stream) after the other. Parallel inside each one, on the CPUs of one node. | Data that fits in the memory of one node. |
| [Chunked](parallelisation/chunking.md) | `uv run evaluate` with `distributed.enabled: true` | Each (run, stream) is cut into windows of samples and forecast steps, processed in turn or a few at a time. | Long rollouts or many samples that do not fit in memory, on one node. |
| [MPI](parallelisation/mpi.md) | `evaluate-mpi` | The same chunks, handed out to the ranks of an MPI job. | Large evaluations over several nodes. |

A *(run, stream)* is one stream of one entry of `run_ids`, e.g. `ERA5` of run `ar40mckx`.

## Which mode to choose

1. Start with the serial mode. It needs no configuration.
2. If the job runs out of memory, turn on chunks. Only one window of the data is then in
   memory at a time.
3. If the chunked run is too slow, and the streams split into many chunks, move to MPI.

MPI is not faster by itself. A stream that makes a single chunk is processed by a single rank,
with the CPUs of that rank only, while the serial mode gives it every CPU of the job. A small
evaluation is therefore often faster in one process with all the CPUs than spread over ranks.

## Parallelism inside one process

All three modes share this level. Each process that works on a stream, or on a chunk of it,
spreads the steps below over its CPUs with [joblib](https://joblib.readthedocs.io/):

| Step | One parallel task per | Runs on |
|------|-----------------------|---------|
| Reading the zarr output | sample and forecast step, or slice of the store | processes |
| Computing the scores | forecast step | threads |
| Colour ranges of the maps | forecast step | threads |
| Maps and histograms | forecast step, sample and channel | processes |
| Score maps | map | processes |
| Videos | video | processes |
| PSD, rank-histogram and init-hour figures | figure | processes |

The other summary figures (line plots, ratio plots, heat maps, score cards, bar plots, Q-Q
plots) are drawn one after the other.

If a pool of processes cannot be started, the step runs sequentially and a warning is logged.

### Number of workers

The number of workers is the number of CPUs found, up to `max_workers`. The CPUs are taken from
the first of these that is available:

1. `SLURM_CPUS_PER_TASK`
2. `SLURM_CPUS_ON_NODE`
3. the CPU count of the machine

```yaml
max_workers: 16   # default: 36
```

`max_workers` at the top level applies to every run. A run can set its own value under
`run_ids.<id>.max_workers`.

The plotting steps may use fewer workers than this when the user is close to the limit on the
number of processes (`ulimit -u`).

!!! note
    On a login or shared node without Slurm variables, all the CPUs of the machine count as
    available. Set `max_workers` there.

## Next

- [Chunked evaluation](parallelisation/chunking.md): the `distributed` block, choosing the
  window sizes, and what is exact after merging.
- [Evaluation over MPI](parallelisation/mpi.md): installation, a batch script, logs and errors.
