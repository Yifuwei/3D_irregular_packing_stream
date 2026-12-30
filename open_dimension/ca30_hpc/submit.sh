#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
action=${1:-smoke}
base="${RESULT_DIR:-$PWD/results}"
case "$action" in
 smoke) arr=0;;
 full) arr="0-143%${MAX_PARALLEL:-4}";;
 *) echo 'Usage: bash submit.sh smoke|full'; exit 2;;
esac
mkdir -p "$base"
base=$(cd "$base" && pwd -P)
out=$(mktemp -d "$base/${action}_XXXXXXXX")
mkdir "$out/logs"
opts=(--partition="${PARTITION:-gpu}" --nodes=1 --ntasks=1)
if [[ -n "${ACCOUNT:-}" ]]; then opts+=(--account="$ACCOUNT"); fi
job=$(sbatch --parsable "${opts[@]}" --job-name=ca30 --array="$arr" --gres="${GRES:-gpu:1}" --cpus-per-task=4 --mem="${TASK_MEM:-16G}" --time="${WALLTIME:-04:00:00}" --output="$out/logs/%A_%a.log" run.slurm "$PWD" "$out" "$action")
echo "Array $job -> $out"
if [[ "$action" == full ]]; then
 sbatch "${opts[@]}" --job-name=ca30_report --dependency="afterany:${job%%;*}" --mem=4G --time=00:15:00 --output="$out/logs/report_%j.log" run.slurm "$PWD" "$out" collect
fi
