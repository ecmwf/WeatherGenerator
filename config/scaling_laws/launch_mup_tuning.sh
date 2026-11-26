#!/bin/bash
# Phase 0 muP tuning grid (see mup_tuning.md). Run from a WeatherGenerator-private checkout that is
# the sibling of this WeatherGenerator checkout. Prints the launch commands; --submit launches.
#   ./launch_mup_tuning.sh A
#   LR=1e-3 ./launch_mup_tuning.sh B --submit
#   LR=1e-3 WD=4e-5 ./launch_mup_tuning.sh C
#   LR=1e-3 WD=4e-5 INIT="training_config.optimizer.mup.init_std=1.0" ./launch_mup_tuning.sh D
set -euo pipefail
stage=${1:?stage A-E}
submit=${2:-}
CFG=../WeatherGenerator/config/scaling_laws
NODES=2
# Jupiter QOS: max 12 h per job (the slurm script default); 3 chained jobs = 36 h
SLURM="--nodes $NODES --chain-jobs 3"
WD_OPT() { echo "training_config.optimizer.weight_decay_per_step=$1"; }
LR_OPT() { echo "training_config.learning_rate_scheduling.lr_max=$1"; }

launch() {
  local id=$1; shift
  local width=$1; shift
  local cfgs="$CFG/base_scaling.yml"
  [ -n "$width" ] && cfgs="$cfgs $CFG/width_s$width.yml"
  local cmd="./hpc/launch-slurm.py --run-id $id --config $cfgs --options $* $SLURM"
  echo "$cmd"
  if [ "$submit" == "--submit" ]; then eval "$cmd"; fi
}

need() { for v in "$@"; do [ -n "${!v:-}" ] || { echo "set $v"; exit 1; }; done; }
half() { python3 -c "print(f'{$1/2:g}')"; }
dbl() { python3 -c "print(f'{$1*2:g}')"; }

case $stage in
A)
  for lr in 2.5e-4 5e-4 1e-3 2e-3 4e-3; do
    launch "scl0a_lr$lr" "" "$(LR_OPT $lr)"
  done ;;
B)
  need LR
  for wd in 0 4e-5 1.6e-4; do
    launch "scl0b_lr${LR}_wd$wd" "" "$(LR_OPT $LR) $(WD_OPT $wd)"
  done ;;
C)
  need LR WD
  launch "scl0c_init0.5" "" "$(LR_OPT $LR) $(WD_OPT $WD) training_config.optimizer.mup.init_std=0.5"
  launch "scl0c_init2" "" "$(LR_OPT $LR) $(WD_OPT $WD) training_config.optimizer.mup.init_std=2.0"
  launch "scl0c_outzero" "" "$(LR_OPT $LR) $(WD_OPT $WD) training_config.optimizer.mup.output_init=zero"
  ;;
D)
  need LR WD
  for s in 0.5 2; do
    for lr in $(half $LR) $LR $(dbl $LR); do
      launch "scl0d_s${s}_lr$lr" "$s" "$(LR_OPT $lr) $(WD_OPT $WD) ${INIT:-}"
    done
  done ;;
E)
  need LR WD
  launch "scl0e_seed2" "" "$(LR_OPT $LR) $(WD_OPT $WD) ${INIT:-}" ;;
*) echo "unknown stage $stage"; exit 1 ;;
esac
