#!/usr/bin/env bash
# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

# Latent hindcast twin of inference_sdnbfpve_40step_array_ag_3_months.sbatch: IDENTICAL
# sampling/date logic (eight 40-step samples per array task, tasks tiling consecutive
# 48-hour blocks from FIRST_SOURCE_START), but it writes only the latent states:
#   * test_config.output.streams=[latent] -- no physical output (~223 GB per task otherwise);
#     PHYSICAL_STREAMS=ERA5 adds a physical stream for checks against reference runs;
#   * run ids name their first source window (lat20230601t0000sdnb) instead of an array
#     index, so launches for different periods cannot collide;
#   * the aarch64 venv is the shared $VENV, not the checkout's .venv.
#
# Each task writes 8 samples x 41 latent states (encoded state 0 + 40 forecast steps).
#
# Submit from the WeatherGenerator root, with the first source window of task 0. Pass
# settings with --export=ALL,...: the ECMWF sbatch wrapper adds its own --export, so
# plain environment variables do not reach the job.
#   sbatch --export=ALL,FIRST_SOURCE_START=2023-06-01T00:00 --array=0-14 \
#       scripts/inference_sdnbfpve_latents_ag.sbatch
# TASK_OFFSET is added to the array index (Slurm arrays stop at index 1000), and RUN_TAG
# replaces the run-id suffix (production runs use sdnbraw, or sdnbrt with STREAMS_DIR).
# STREAMS_DIR points at stream overrides merged over the checkpoint's streams, e.g. the
# real-time-style inputs (live-processor stores, offgrid ERA5) in scripts/latents/streams_rt.
# RESULTS_ROOT must be the results directory of path_shared_working_dir in the private config.

#SBATCH --qos=ng
#SBATCH --account=ecwegen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --job-name=wg-lat-f40
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

FROM_RUN_ID=sdnbfpve
MINI_EPOCH=-1
FORECAST_STEPS=40
FORECAST_CHUNK_SIZE=1                 # value proven interactively on ag for this checkpoint
FIRST_SOURCE_START=${FIRST_SOURCE_START:?Set FIRST_SOURCE_START, e.g. 2023-06-01T00:00.}
INPUT_STEP_HOURS=6
NUM_SAMPLES_PER_TASK=8
# 1 input step + 1 selected window + (40 forecast steps + offset 1) * 6 h,
# widened by NUM_SAMPLES_PER_TASK windows so all 8 samples survive check_samples.
LOCAL_TEST_RANGE_HOURS=258
# comma-separated physical streams to write besides the latents (default: none)
PHYSICAL_STREAMS=${PHYSICAL_STREAMS:-}
STREAMS_DIR=${STREAMS_DIR:-}
VENV=${VENV:-/ec/res4/scratch/ecm8347/real-time-data-download/gh200/venv_latent}
RESULTS_ROOT=${RESULTS_ROOT:-/ec/res4/scratch/ecm8774/weathergen/shared_work/results}

task_id=$(( ${SLURM_ARRAY_TASK_ID:?This script must run as a Slurm array task.} + ${TASK_OFFSET:-0} ))
# Advance each task by exactly its own NUM_SAMPLES_PER_TASK windows
# (INPUT_STEP_HOURS each) so consecutive tasks tile without overlap or grid drift.
source_start=$(date -u --date="$FIRST_SOURCE_START UTC + $((task_id * INPUT_STEP_HOURS * NUM_SAMPLES_PER_TASK)) hours" '+%Y-%m-%dT%H:%M')
source_end=$(date -u --date="$source_start UTC + $INPUT_STEP_HOURS hours" '+%Y-%m-%dT%H:%M')
test_start=$(date -u --date="$source_start UTC - $INPUT_STEP_HOURS hours" '+%Y-%m-%dT%H:%M')
test_end=$(date -u --date="$test_start UTC + $((LOCAL_TEST_RANGE_HOURS + NUM_SAMPLES_PER_TASK * INPUT_STEP_HOURS)) hours" '+%Y-%m-%dT%H:%M')
run_id="lat$(date -u --date="$source_start UTC" '+%Y%m%dt%H%M')${RUN_TAG:-sdnb}"

output_streams="latent"
[[ -n "$PHYSICAL_STREAMS" ]] && output_streams="$PHYSICAL_STREAMS,latent"

weathergen_home=${SLURM_SUBMIT_DIR:?Submit this script from the WeatherGenerator root.}
if [[ -e "$RESULTS_ROOT/$run_id" ]]; then
    echo "Refusing to overwrite existing inference output: $RESULTS_ROOT/$run_id" >&2
    exit 2
fi
if [[ ! -x "$VENV/bin/torchrun" ]]; then
    echo "WeatherGenerator venv not found: $VENV" >&2
    exit 2
fi
private_config="$(dirname "$weathergen_home")/WeatherGenerator-private/hpc/hpc2020/config/paths.yml"
if [[ ! -f "$private_config" ]]; then
    echo "Missing ag private config: $private_config" >&2
    exit 2
fi

# ag (aarch64) runtime -- the three fixes from the N320 port: resolve the
# checkpoint via the private config (platform-env.py has no ag rule), give
# flash-attn its GLIBCXX (gcc/15.2.0), and de-fragment the allocator (the var
# was renamed from PYTORCH_CUDA_ALLOC_CONF in torch 2.9).
export WEATHERGEN_PRIVATE_CONF="$private_config"
export LD_LIBRARY_PATH="/usr/local/apps/gcc/15.2.0/lib64:${LD_LIBRARY_PATH:-}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "$weathergen_home"
echo "run_id=$run_id source_interval=[$source_start, $source_end) output_streams=[$output_streams]"
echo "test_interval=[$test_start, $test_end) git=$(git rev-parse HEAD) streams=${STREAMS_DIR:-checkpoint}"
"$VENV/bin/torchrun" --nproc-per-node=4 \
    src/weathergen/run_train.py inference \
    --from-run-id "$FROM_RUN_ID" \
    --mini-epoch "$MINI_EPOCH" \
    --run-id "$run_id" \
    --private-config "$private_config" \
    --options \
        data_loading.num_workers=0 \
        data_loading.num_workers_validation=0 \
        data_loading.persistent_workers=false \
        test_config.samples_per_mini_epoch="$NUM_SAMPLES_PER_TASK" \
        test_config.output.num_samples="$NUM_SAMPLES_PER_TASK" \
        test_config.output.streams="[$output_streams]" \
        test_config.shuffle=false \
        test_config.start_date="$test_start" \
        test_config.end_date="$test_end" \
        test_config.forecast.num_steps="$FORECAST_STEPS" \
        test_config.forecast.chunk_size="$FORECAST_CHUNK_SIZE" \
        test_config.compute_full_validation_loss=false \
        test_config.skip_target_values=true \
        ${STREAMS_DIR:+"streams_directory=$STREAMS_DIR"}

test -s "$RESULTS_ROOT/$run_id/validation_chkpt00000_rank0000.zip"
