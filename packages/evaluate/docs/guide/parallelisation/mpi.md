# Evaluation over MPI

`evaluate-mpi` runs the [chunks](chunking.md) of a chunked evaluation on the ranks of an MPI job,
on one or several nodes. It takes the same options as `evaluate`.

## Installation

It needs an MPI library with `MPI_THREAD_MULTIPLE` support, and the `mpi` extra, which builds
`mpi4py` against that library:

```bash
# load the MPI module of your system first
uv sync --extra mpi
```

Do this once, before submitting the job.

## Running

Give the size of the chunks in the config. `enabled` can be left out: under `evaluate-mpi` it is
`auto`, which turns the chunks on when there is more than one rank.

```yaml
max_workers: 32
distributed:
  chunks:
    forecast_step: 5
    sample: all
```

A Slurm script to adapt to your system:

```bash
#!/bin/bash
#SBATCH --job-name=fasteval
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00

# load the MPI module used for `uv sync --extra mpi`

srun --mpi=pmix --cpus-per-task=32 --kill-on-bad-exit=1 \
  .venv/bin/python -m weathergen.evaluate.distributed.mpi --config myconfig.yml
```

!!! warning
    Start the Python of the virtual environment directly, as above, and not through `uv run`.
    With `uv run`, every rank would try to rebuild the packages at the same time, and the job
    may not end.

`distributed.enabled` and the number of ranks decide what runs:

| `enabled` | One rank | Several ranks |
|-----------|----------|---------------|
| `auto` (default) | serial | chunks on the ranks |
| `true` | chunks one after the other, with a warning | chunks on the ranks |
| `false` | serial | serial, on rank 0 only |

## How the work is distributed

Rank 0 is the master and the other ranks are workers.

```text
              rank 0 (master)
   cuts the streams, merges, writes the scores,
   draws the summary plots, uploads to MLflow
        |              |              |
     rank 1         rank 2         rank 3 ...
     chunk          chunk          chunk
```

- The master processes no chunk itself. With `N` ranks, `N - 1` chunks run at a time.
- The streams of all runs progress together. A free worker takes the next chunk that is ready,
  from any stream, so a long stream does not hold the others back.
- Inside a chunk, a worker uses its own CPUs as described in
  [Parallelism inside one process](../parallelisation.md#parallelism-inside-one-process).

## Choosing the resources

- **Ranks**: more than the number of chunks plus one brings nothing. Chunks are counted over all
  runs and streams.
- **CPUs per rank**: a rank uses up to `max_workers` of its `--cpus-per-task`. Keep the ranks per
  node times the CPUs per task within the CPUs of the node.
- **Memory**: each worker holds one chunk. If a node runs out of memory, put fewer ranks on it or
  make the chunks smaller.
- **Chunk size**: make several chunks per worker, so that the work stays balanced. The results
  of one chunk must also stay below 2 GiB, the limit of an MPI message. With `score_map` on a
  fine grid, use smaller windows of forecast steps.

## Logs and errors

Every rank writes its own log:

```text
<summary_dir>/logs/evaluation_<job id>.<step id>_rank<N>.log
```

Outside Slurm, `pid<process id>` replaces the job and step ids. The log of the master follows the
progress of the run; those of the workers show each chunk with its samples and forecast steps.

If a chunk fails, its (run, stream) is dropped and the others continue. The errors are reported at
the end and the job exits with a non-zero status. After fixing the cause, run the same command
again: the streams already scored are read from the [score cache](../config/score-caching.md),
unless `score_map` or `init_hour` is requested.
