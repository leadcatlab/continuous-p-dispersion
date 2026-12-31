#!/usr/bin/env bash
# Every result of the paper with the version 3 solver, on SLURM.
#
# LAUNCH, on a login node, from the repository root, after the one-time setup in slurm/env.sh.example:
#
#   git checkout v3.0 && git pull && cp slurm/env.sh.example slurm/env.sh && ./slurm/sweep.sh
#
# Watch:    squeue -u $USER
# Results:  supplement/v3/ (tables/, configurations/, benchmark/, certificates/). The sweep's tables are written as soon
#           as the sweep ends, before the other jobs finish. To build them by hand at any time:
#               source slurm/env.sh && python -m tsgo.experiments.tables
# Resume:   run ./slurm/sweep.sh again after a timeout or failure, once no job is left. Finished runs are skipped.
#
# What it submits:
#   sweep    6,110 runs: 5 containers x 3 metrics x the p grid x 20 seeds, the H-box under l-inf at p = 56, and
#            Stoyan & Yaskov (10 seeds).
#   bench    1,410 trials: TSGO, IPOPT, SLSQP and Gurobi at equal time, with the previous results' budgets. Runs beside
#            the sweep.
#   plan     after the sweep: tables, then the counts where Stoyan & Yaskov fell short of the previous results.
#   topup    after plan: 64 more seeds for each of those counts. Exits at once if there are none.
#   certify  after the sweep: 22 one-hour Gurobi optimality certificates.
#   tables   after everything: the final tables and checks.
#
# Settings (environment variables): SWEEP_WORKERS (24), BENCH_WORKERS (12), CPUS per worker (16), MEM per worker (32G),
# TIME per worker (24:00:00), SBATCH_FLAGS.
set -euo pipefail
cd "$(dirname "$0")/.."

SWEEP_WORKERS="${SWEEP_WORKERS:-24}"
BENCH_WORKERS="${BENCH_WORKERS:-12}"
CPUS="${CPUS:-16}"
MEM="${MEM:-32G}"
TIME="${TIME:-24:00:00}"
SBATCH_FLAGS="${SBATCH_FLAGS:---partition=IllinoisComputes --account=mornik-ic}"
Q=jobs/v3
LOGS=jobs/v3/logs
mkdir -p "$Q" "$LOGS" supplement/v3

if squeue -h -u "$USER" -o %j | grep -q '^cpd-'; then
  echo "cpd- jobs are still queued or running (squeue -u $USER). Cancel them or wait." >&2
  exit 1
fi

# Every result comes from one commit.
if [ -n "$(git status --porcelain -- src data slurm)" ]; then
  echo "src/, data/ or slurm/ have uncommitted changes. Commit them first." >&2
  exit 1
fi
head=$(git rev-parse --short HEAD)
if [ -f supplement/v3/COMMIT ] && [ "$(cat supplement/v3/COMMIT)" != "$head" ] \
  && ! git diff --quiet "$(cat supplement/v3/COMMIT)" HEAD -- src data; then
  echo "supplement/v3 holds results of commit $(cat supplement/v3/COMMIT) and the code has changed." >&2
  echo "Move supplement/v3 and jobs/v3 aside first." >&2
  exit 1
fi

# Fail now, not at night: imports, the solvers of the comparison and a full Gurobi license.
source slurm/env.sh
python - <<'PY'
import cyipopt  # noqa: F401
import gurobipy as gp

from tsgo.experiments.baselines import multi_start
from tsgo.experiments.cells import Run

model = gp.Model()
model.Params.OutputFlag = 0
model.addVars(3000)
model.optimize()  # the free license stops at 2000 variables
for solver in ('ipopt', 'slsqp'):
    assert multi_start(solver, Run('cube', 'EUCLIDEAN', 4, 0), 2.0)['best'] > 0, solver
print('[sweep] solvers and license are fine')
PY
python -m tsgo.experiments.run cube EUCLIDEAN 1 0  # one run of the sweep, as a check
echo "$head" > supplement/v3/COMMIT

python -m tsgo.experiments.queues sweep
python -m tsgo.experiments.queues bench
rm -rf "$Q"/*.queue.claims "$Q/topup.queue"

submit() { # name, then sbatch arguments
  local name=$1
  shift
  # shellcheck disable=SC2086
  sbatch --parsable $SBATCH_FLAGS --job-name="cpd-$name" --output="$LOGS/${name}_%j.out" "$@"
}

workers() { # name, number, queue, reserved seconds, dependency -> job ids joined by ':'
  local ids="" id i
  for ((i = 1; i <= $2; i++)); do
    id=$(submit "$1" ${5:+--dependency=$5} --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" \
      --export=ALL,QUEUE="$3",RESERVE="$4" slurm/worker.sbatch)
    ids="$ids${ids:+:}$id"
  done
  echo "$ids"
}

job() { # name, dependency, hours, memory, command
  submit "$1" --dependency="$2" --cpus-per-task=1 --mem="$4" --time="$3:00:00" \
    --wrap="bash -c 'source slurm/env.sh && $5'"
}

# Reserved: a sweep run takes at most 30 minutes and what is under way then. The longest budget is 96 minutes.
sweep=$(workers sweep "$SWEEP_WORKERS" "$Q/sweep.queue" 3600 "")
bench=$(workers bench "$BENCH_WORKERS" "$Q/bench.queue" 7200 "")
plan=$(job plan "afterany:$sweep" 1 8G "python -m tsgo.experiments.tables && python -m tsgo.experiments.queues topup")
topup=$(workers topup 8 "$Q/topup.queue" 3600 "afterany:$plan")

certificates=""
for c in cube tetrahedron; do
  for p in 1 2 3 4 5 6 7 8 9 10 20; do
    id=$(job certify "afterany:$sweep" 2 8G "python -m tsgo.experiments.certify $c $p")
    certificates="$certificates${certificates:+:}$id"
  done
done

tables=$(job tables "afterany:$bench:$topup:$certificates" 1 16G "python -m tsgo.experiments.tables")
echo "[sweep] commit $head. Submitted: $SWEEP_WORKERS sweep and $BENCH_WORKERS bench workers, plan $plan, tables $tables."
echo "[sweep] watch with: squeue -u $USER"
