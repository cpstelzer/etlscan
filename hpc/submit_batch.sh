#!/usr/bin/env bash
set -eu
# Enable pipefail if supported (older shells or mis-invocations may not support it)
(set -o pipefail) 2>/dev/null && set -o pipefail

# Usage (leo5, Slurm):
#   ./submit_batch.sh /path/to/data_root
# where /path/to/data_root contains part1/, part2/, ...
# Submits one job per part*/ directory. All resource requests (CPUs, memory, time)
# are the #SBATCH lines of submit_ws_job.slrm, the single source of truth.
# The SGE counterpart for leo4 is submit_batch_sge.sh.

DATA_ROOT="${1:-}"

# The clone of the repository; the job script is taken from it.
export REPO_ROOT="${REPO_ROOT:-${SCRATCH}/wellscanner/etlscan}"
SLURM_SCRIPT="${REPO_ROOT}/hpc/submit_ws_job.slrm"

if [[ -z "$DATA_ROOT" ]]; then
  echo "ERROR: Missing argument."
  echo "Usage: $0 /path/to/data_root"
  exit 1
fi

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "ERROR: Not a directory: $DATA_ROOT"
  exit 1
fi

if [[ ! -f "$SLURM_SCRIPT" ]]; then
  echo "ERROR: Slurm script not found: $SLURM_SCRIPT"
  exit 1
fi

# Find immediate subdirectories named part*
mapfile -t subdirs < <(find "$DATA_ROOT" -mindepth 1 -maxdepth 1 -type d -name "part*" | sort)

if [[ "${#subdirs[@]}" -eq 0 ]]; then
  echo "ERROR: No subdirectories matching 'part*' found under: $DATA_ROOT"
  exit 1
fi

echo "Submitting ${#subdirs[@]} jobs found under:"
echo "  $DATA_ROOT"
echo "Using Slurm script:"
echo "  $SLURM_SCRIPT"
echo

for subdir in "${subdirs[@]}"; do
  abs_subdir="$(readlink -f "$subdir")"
  echo "sbatch \"$SLURM_SCRIPT\" \"$abs_subdir\""
  sbatch "$SLURM_SCRIPT" "$abs_subdir"
done
