#!/usr/bin/env bash
# Rerun the semilinear experiments (UCD3 in unconstrained, CCD3 in
# control_constrained) serially, build the figures and tables, and pack the outputs.
#
# usage: experiments/run_semilinear.sh [--check]
#   --check  first run the IMEX lowering and CCD3 wiring tests; stop if they fail.
#   Works from any cwd.
#
# One experiment at a time, each in its own Python process with --workers 1, and
# one BLAS thread, so no two runs ever share the machine.  A failing or killed
# experiment is logged and the next one starts; the exit code is 1 if any step
# failed.  The script refuses to start while another experiment CLI is running.
# The figure and table builders use every result present, so a results tree that
# also holds other experiments gets their outputs rebuilt too.
#
# Environment overrides:
#   CONDA_BASE  conda install prefix          (default: ~/opt/miniconda3)
#   CONDA_ENV   environment name              (default: ocpde-fenicsx)
#   UC_IDS      unconstrained experiment ids  (default: every UCD3 spec)
#   CC_IDS      control-constrained ids       (default: every CCD3 spec but
#                                              smoke_ccd3)
#
# Logs go to experiments/<suite>/results/_logs/<stamp>/ (one file per step), and a
# summary of every step's exit code and wall time to summary.txt there.  The
# results, semilinear figures and tables, and logs of the run are packed into
# semilinear_results_<stamp>.tar.gz at the repo root.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BASE="${CONDA_BASE:-$HOME/opt/miniconda3}"
CONDA_ENV="${CONDA_ENV:-ocpde-fenicsx}"

CHECK=0
for arg in "$@"; do
    case "$arg" in
        --check) CHECK=1 ;;
        *) echo "usage: $0 [--check]" >&2; exit 2 ;;
    esac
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

if [[ -z "${UC_IDS:-}" ]]; then
    UC_IDS="$(python -c "from experiments.unconstrained.harness.catalog import CATALOG
print(*[k for k, s in CATALOG.items() if s.problem == 'ucd3'])")" || exit 2
fi
if [[ -z "${CC_IDS:-}" ]]; then
    CC_IDS="$(python -c "from experiments.control_constrained.harness.catalog import CATALOG
print(*[k for k, s in CATALOG.items() if s.problem == 'ccd3' and k != 'smoke_ccd3'])")" \
        || exit 2
fi

STAMP="$(date +%y%m%d_%H%M%S)"
FAILED=0
if GIT="$(git rev-parse --short HEAD 2>/dev/null)"; then
    git diff --quiet HEAD || GIT+=" (dirty)"
else
    GIT=none
fi

# step LOG_DIR NAME CMD...: run one command, log it, record its exit code.
step() {
    local log_dir=$1 name=$2; shift 2
    local log="$log_dir/$name.log" t0=$SECONDS rc
    local suite="${log_dir%/results/_logs/*}"
    printf '[%s] %s %s ... ' "$(date +%H:%M:%S)" "${suite##*/}" "$name"
    "$@" > "$log" 2>&1
    rc=$?
    local dt=$(( SECONDS - t0 ))
    local wall
    wall="$(printf '%dh%02dm%02ds' $((dt / 3600)) $((dt % 3600 / 60)) $((dt % 60)))"
    if (( rc == 0 )); then echo "ok ($wall)"; else echo "FAILED rc=$rc ($wall), see $log"; FAILED=1; fi
    printf '%-40s rc=%-4s %s\n' "$name" "$rc" "$wall" >> "$log_dir/summary.txt"
    return "$rc"
}

# start_log SUITE: create the suite's log directory and its summary header.
start_log() {
    local dir="$REPO/experiments/$1/results/_logs/$STAMP"
    mkdir -p "$dir"
    {
        echo "suite    $1 (semilinear)"
        echo "started  $(date -Is)"
        echo "host     $(hostname)"
        echo "git      $GIT"
        echo "env      $CONDA_ENV"
        echo
    } > "$dir/summary.txt"
    echo "$dir"
}

UC_LOG="$(start_log unconstrained)"
CC_LOG="$(start_log control_constrained)"

if (( CHECK )); then
    step "$UC_LOG" check_wiring python -m pytest -q -p no:cacheprovider \
        tests/test_semi_implicit_spacetime.py \
        tests/experiments/test_control_constrained_ccd3_smoke.py \
        || { echo "wiring check failed; no experiment was run." >&2; exit 1; }
fi

for exp_id in $UC_IDS; do
    step "$UC_LOG" "$exp_id" python -m experiments.unconstrained.cli run "$exp_id" --workers 1
done
for exp_id in $CC_IDS; do
    step "$CC_LOG" "$exp_id" python -m experiments.control_constrained.cli run "$exp_id" --workers 1
done

for suite in unconstrained control_constrained; do
    log_dir="$UC_LOG"; [[ $suite == control_constrained ]] && log_dir="$CC_LOG"
    step "$log_dir" figures python -m "experiments.$suite.cli" figures
    step "$log_dir" tables python -m "experiments.$suite.cli" tables
    { echo; echo "finished $(date -Is)"; } >> "$log_dir/summary.txt"
done

# Pack this run's results and logs and the semilinear figures and tables.
ARCHIVE="semilinear_results_$STAMP.tar.gz"
files=()
for exp_id in $UC_IDS; do
    [[ -d experiments/unconstrained/results/$exp_id ]] \
        && files+=("experiments/unconstrained/results/$exp_id")
done
for exp_id in $CC_IDS; do
    [[ -d experiments/control_constrained/results/$exp_id ]] \
        && files+=("experiments/control_constrained/results/$exp_id")
done
shopt -s nullglob
files+=(experiments/unconstrained/figures/*semilinear*
        experiments/unconstrained/tables/out/*semilinear*
        experiments/control_constrained/figures/*semilinear*
        experiments/control_constrained/tables/out/*ccd3*)
shopt -u nullglob
files+=("${UC_LOG#"$REPO"/}" "${CC_LOG#"$REPO"/}")
if tar -czf "$ARCHIVE" "${files[@]}"; then
    echo "packed $REPO/$ARCHIVE"
else
    echo "packing failed" >&2
    FAILED=1
fi

exit "$FAILED"
