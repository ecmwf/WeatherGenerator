#!/bin/bash
# Poll the shared results dir and move every finished raw production latent run
# (lat<YYYYMMDD>t<HHMM>sdnbraw or ...sdnbrt) unchanged to the raw archive with move_raw.py,
# which deletes the scratch copy only after the archived copy matched by SHA-256 and passed
# its checks.
# Several workers can run at once: each claims a run with an atomic mkdir lock first.
# A run counts as finished when its inference log says "Finished inference run with id: <run>",
# it has 4 rank zips, and none was modified in the last 10 minutes. (Zip mtimes alone are not
# enough: on 2023-11-27 a run was picked up 2 minutes before its job ended; the size check
# caught it and the retry succeeded.)
# Usage, from the WeatherGenerator root, where the inference job logs are in logs/:
#   sbatch [--export=ALL,PYTHON=...,RESULTS_ROOT=...] scripts/latents/move_worker.sbatch [DEST_ROOT]
# PYTHON needs numpy and zarr 3; RESULTS_ROOT as in inference_sdnbfpve_latents_ag.sbatch.
#SBATCH --job-name=wg-lat-move
#SBATCH --qos=nf
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.log
set -uo pipefail
DEST=${1:-/ec/weathergen/latents/sdnbfpve-v1-raw}
RESULTS=${RESULTS_ROOT:-/ec/res4/scratch/ecm8774/weathergen/shared_work/results}
PYTHON=${PYTHON:-python3}
WG=${SLURM_SUBMIT_DIR:?Submit this script from the WeatherGenerator root.}
JOBLOGS=$WG/logs
LOCKS=$WG/logs/locks-move
mkdir -p "$LOCKS"
cd "$WG"
while true; do
    for run in "$RESULTS"/lat[0-9]*t[0-9][0-9][0-9][0-9]sdnb{raw,rt}; do
        [[ -d "$run" ]] || continue
        [[ $(ls "$run"/validation_chkpt*_rank*.zip 2>/dev/null | wc -l) -eq 4 ]] || continue
        [[ -z $(find "$run" -name '*.zip' -mmin -10) ]] || continue
        name=$(basename "$run")
        grep -qs "Finished inference run with id: $name" "$JOBLOGS"/wg-lat-f40-*.out || continue
        [[ $(cat "$LOCKS/$name.failed" 2>/dev/null | wc -l) -lt 3 ]] || continue
        mkdir "$LOCKS/$name" 2>/dev/null || continue
        [[ -d "$run" ]] || { rmdir "$LOCKS/$name"; continue; }
        echo "$(date -u +%FT%TZ) $SLURM_JOB_ID moving $name"
        if "$PYTHON" -I scripts/latents/move_raw.py "$run" "$DEST" --delete-source; then
            echo "$(date -u +%FT%TZ) done $name"
        else
            echo "$(date -u +%FT%TZ) $SLURM_JOB_ID" >> "$LOCKS/$name.failed"
            echo "$(date -u +%FT%TZ) FAILED $name (attempt $(wc -l < "$LOCKS/$name.failed"))"
        fi
        rmdir "$LOCKS/$name"
    done
    echo "$(date -u +%FT%TZ) waiting; $(ls -d "$RESULTS"/lat*sdnb{raw,rt} 2>/dev/null | wc -l) runs on scratch"
    sleep 300
done
