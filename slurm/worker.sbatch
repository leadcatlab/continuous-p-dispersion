#!/usr/bin/env bash
# One worker of slurm/sweep.sh: it runs $SLURM_CPUS_PER_TASK single-core command lines at a time from the shared queue
# $QUEUE. A slot claims a line by creating $QUEUE.claims/<line number> (mkdir is atomic on the shared filesystem), so no
# line runs twice. A finished line leaves a file "done" there. A worker stops claiming once less than $RESERVE seconds
# of its time limit remain, so that no run is cut off.
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
# One core per run: a threaded BLAS would make runs compete, and their times could not be compared.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

[ -s "$QUEUE" ] || { echo "[worker] $QUEUE is empty, nothing to do"; exit 0; }
left=$(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '
  NF==4 {print ($1*86400)+($2*3600)+($3*60)+$4; next}
  NF==3 {print ($1*3600)+($2*60)+$3; next}
  NF==2 {print ($1*60)+$2}')
end=$(($(date +%s) + left))
echo "[worker $SLURM_JOB_ID] $(hostname), $SLURM_CPUS_PER_TASK slots, queue $QUEUE"
mapfile -t LINES < "$QUEUE"
mkdir -p "$QUEUE.claims"

slot() {
  local n
  for ((n = 1; n <= ${#LINES[@]}; n++)); do
    [ "$(date +%s)" -lt $((end - RESERVE)) ] || break
    [ -e "$QUEUE.claims/$n" ] && continue
    mkdir "$QUEUE.claims/$n" 2>/dev/null || continue
    if bash -c "${LINES[n - 1]}"; then
      touch "$QUEUE.claims/$n/done"
    else
      echo "[worker $SLURM_JOB_ID] FAILED line $n: ${LINES[n - 1]}"
    fi
  done
}

for ((i = 0; i < SLURM_CPUS_PER_TASK; i++)); do slot & done
wait
echo "[worker $SLURM_JOB_ID] done $(date)"
