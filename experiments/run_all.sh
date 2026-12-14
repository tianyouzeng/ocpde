#!/usr/bin/env bash
# Run every experiment of the three suites serially, then build the figures and tables.
#
# usage: experiments/run_all.sh [SUITE ...]
#   SUITE is unconstrained, control_constrained or state_constrained (default: all
#   three, in that order).  Works from any cwd.
#
# One experiment at a time, each in its own Python process with --workers 1, and
# one BLAS thread, so no two runs ever share the machine.  A failing or killed
# experiment is logged and the next one starts; the exit code is 1 if any step
# failed.  The script refuses to start while another experiment CLI is running.
#
# Environment overrides:
#   CONDA_BASE  conda install prefix  (default: ~/opt/miniconda3)
#   CONDA_ENV   environment name      (default: ocpde-fenicsx)
#
# Logs go to experiments/<suite>/results/_logs/<stamp>/ (one file per step), and a
# summary of every step's exit code and wall time to summary.txt there.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BASE="${CONDA_BASE:-$HOME/opt/miniconda3}"
CONDA_ENV="${CONDA_ENV:-ocpde-fenicsx}"
ALL_SUITES=(unconstrained control_constrained state_constrained)
if (( $# )); then SUITES=("$@"); else SUITES=("${ALL_SUITES[@]}"); fi

for s in "${SUITES[@]}"; do
    [[ " ${ALL_SUITES[*]} " == *" $s "* ]] || { echo "unknown suite: $s" >&2; exit 2; }
done

if pgrep -f "python[0-9.]* -m experiments\.[a-z_]+\.cli" > /dev/null; then
    echo "experiment processes are already running; stop them first:" >&2
    pgrep -af "python[0-9.]* -m experiments\.[a-z_]+\.cli" >&2
    exit 2
fi

# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh" && conda activate "$CONDA_ENV" || exit 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src"
cd "$REPO" || exit 2

STAMP="$(date +%y%m%d_%H%M%S)"
FAILED=0
if GIT="$(git rev-parse --short HEAD 2>/dev/null)"; then
    git diff --quiet HEAD || GIT+=" (dirty)"
else
    GIT=none
fi

# step SUITE NAME CLI-ARGS...: run one CLI call, log it, record its exit code.
step() {
    local suite=$1 name=$2; shift 2
    local log="$LOG_DIR/$name.log" t0=$SECONDS rc
    printf '[%s] %s %s ... ' "$(date +%H:%M:%S)" "$suite" "$name"
    python -m "experiments.$suite.cli" "$@" > "$log" 2>&1
    rc=$?
    local dt=$(( SECONDS - t0 ))
    local wall
    wall="$(printf '%dh%02dm%02ds' $((dt / 3600)) $((dt % 3600 / 60)) $((dt % 60)))"
    if (( rc == 0 )); then echo "ok ($wall)"; else echo "FAILED rc=$rc ($wall), see $log"; FAILED=1; fi
    printf '%-40s rc=%-4s %s\n' "$name" "$rc" "$wall" >> "$LOG_DIR/summary.txt"
}

for suite in "${SUITES[@]}"; do
    LOG_DIR="$REPO/experiments/$suite/results/_logs/$STAMP"
    mkdir -p "$LOG_DIR"
    {
        echo "suite    $suite"
        echo "started  $(date -Is)"
        echo "host     $(hostname)"
        echo "git      $GIT"
        echo "env      $CONDA_ENV"
        echo
    } > "$LOG_DIR/summary.txt"

    if ! ids="$(python -c "from experiments.$suite.harness.catalog import all_exp_ids; print(*all_exp_ids())")"; then
        echo "$suite: cannot read the catalog" | tee -a "$LOG_DIR/summary.txt" >&2
        FAILED=1
        continue
    fi
    for exp_id in $ids; do
        step "$suite" "$exp_id" run "$exp_id" --workers 1
    done
    step "$suite" figures figures
    step "$suite" tables tables
    { echo; echo "finished $(date -Is)"; } >> "$LOG_DIR/summary.txt"
done

exit "$FAILED"
