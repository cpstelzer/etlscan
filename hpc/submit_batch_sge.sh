#!/usr/bin/env bash
set -eu
(set -o pipefail) 2>/dev/null && set -o pipefail

# Usage (leo4, SGE):
#   ./submit_batch_sge.sh /path/to/data_root
# where /path/to/data_root contains part1/, part2/, ...
# Submits one job per part*/ directory. All resource requests (queue, memory, time)
# are the #$ lines of submit_ws_job.sge, the single source of truth.
# The Slurm counterpart for leo5 is submit_batch.sh.

DATA_ROOT="${1:-}"

# The clone of the repository; the job script is taken from it.
REPO_ROOT="${REPO_ROOT:-${SCRATCH}/wellscanner/etlscan}"
SGE_SCRIPT="${REPO_ROOT}/hpc/submit_ws_job.sge"

if [[ -z "$DATA_ROOT" ]]; then
  echo "ERROR: Missing argument."
  echo "Usage: $0 /path/to/data_root"
  exit 1
fi

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "ERROR: Not a directory: $DATA_ROOT"
  exit 1
fi

if [[ ! -f "$SGE_SCRIPT" ]]; then
  echo "ERROR: SGE script not found: $SGE_SCRIPT"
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
echo "Using SGE script:"
echo "  $SGE_SCRIPT"
echo

for subdir in "${subdirs[@]}"; do
  abs_subdir="$(readlink -f "$subdir")"
  echo "qsub -v REPO_ROOT=\"$REPO_ROOT\" \"$SGE_SCRIPT\" \"$abs_subdir\""
  qsub -v REPO_ROOT="$REPO_ROOT" "$SGE_SCRIPT" "$abs_subdir"
done
