#!/bin/bash
# Submit a range of latent array tasks in chunks that fit under the QoS job-submit limit,
# retrying each chunk every 5 minutes until Slurm accepts it. Run it from the
# WeatherGenerator root on an ag login node, detached, e.g.
#   nohup scripts/latents/submit_chunks.sh 2023-01-01T00:00 sdnbraw 0 182 40 \
#       > logs/submit-2023.log 2>&1 &
# Arguments: FIRST_SOURCE_START RUN_TAG FIRST_TASK LAST_TASK CHUNK [ACCOUNT]
# ACCOUNT overrides the launcher's #SBATCH --account (ecwegen). STREAMS_DIR, if set in the
# environment, is passed on to the jobs, e.g. for 2024 (real-time inputs, tag sdnbrt):
#   STREAMS_DIR=$PWD/scripts/latents/streams_rt nohup scripts/latents/submit_chunks.sh \
#       2024-01-01T00:00 sdnbrt 0 182 40 > logs/submit-2024.log 2>&1 &
set -uo pipefail
first_source_start=$1 run_tag=$2 first_task=$3 last_task=$4 chunk=$5 account=${6:-}
account_opt=()
[[ -n $account ]] && account_opt=(--account="$account")
[[ -f scripts/inference_sdnbfpve_latents_ag.sbatch ]] || { echo "run from the WeatherGenerator root" >&2; exit 2; }
for ((start = first_task; start <= last_task; start += chunk)); do
    end=$((start + chunk - 1))
    ((end > last_task)) && end=$last_task
    until out=$(sbatch "${account_opt[@]}" --export=ALL,FIRST_SOURCE_START=$first_source_start,RUN_TAG=$run_tag${STREAMS_DIR:+,STREAMS_DIR=$STREAMS_DIR} \
                    --array=$start-$end scripts/inference_sdnbfpve_latents_ag.sbatch 2>&1); do
        echo "$(date -u +%FT%TZ) tasks $start-$end not accepted yet: $(echo "$out" | tail -1)"
        sleep 300
    done
    echo "$(date -u +%FT%TZ) tasks $start-$end${account:+ ($account)}: $out"
done
echo "$(date -u +%FT%TZ) all tasks $first_task-$last_task submitted"
