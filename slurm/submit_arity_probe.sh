#!/usr/bin/env bash
#SBATCH --job-name=nlxocpq_arityprobe
#SBATCH --output=logs/nlxocpq-arityprobe-%j.out
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
# 169 short generations, no query execution. Measured ~1-2 s per case on the smoke, so well under
# an hour; 2h is slack for model load.
#SBATCH --time=02:00:00
#SBATCH --account=<your-project>
#SBATCH --export=ALL

# THE ARITY PREDICTOR GATE -- run this BEFORE the four-rung ablation it guards.
#
# Forcing the root box's variable count to GOLD's took F1 from 0.2162 to 0.3109 (notes 32), the
# largest effect in this project. That is an ORACLE. This probes whether the count can be PREDICTED
# from the question, which is what would make it a system.
#
# ~15 minutes and no query generation, against ~8 GPU-hours for the rung run. The same gate pattern
# rejected the wrong constraint library (notes 30) and caught a grammar that could not express 83%
# of gold (notes 32.2), both before any cluster time was spent.
#
# WHAT PASSING MEANS. Two conditions, and the second is the one that matters:
#   1. beat the constant "always (0,1)", which scores 63.3% by ignoring the question entirely
#      (the fine-tuned model manages 43.8% while generating -- it is WORSE than the constant);
#   2. non-zero recall on the NON-majority arities. The oracle's gain is concentrated in those 51
#      cases (0.0766 -> 0.2228); a predictor scoring 70% by always answering (0,1) captures none
#      of it while looking like progress.
#
# The script prints both, plus the confusion matrix, and states the verdict itself.
#
# The v1/v2 probes (notes 33) ran on the corpus notes 35 later found stale, so their prompts carried
# entity types three logs no longer have. This writes a DATED output per job and a per-job log, so a
# re-run cannot overwrite the run it is meant to supersede.
#
#   sbatch slurm/submit_arity_probe.sh
#   sbatch slurm/submit_arity_probe.sh --limit 20     # extra arguments reach the probe unchanged

set -u
# SLURM copies the batch script into its spool directory before executing it, so
# ${BASH_SOURCE[0]} points at /var/spool/slurm/... and NOT at this file in the repo. The reorg
# (019c2f2) replaced the previous `cd "${SLURM_SUBMIT_DIR:?}"` with a BASH_SOURCE lookup that
# had never been run under sbatch; the first job to try it, 3294532, died on all 8 tasks with
# "FATAL: /var/spool/slurm/src/check_eval_deps.py not found".
#
# $SLURM_SUBMIT_DIR (where sbatch was invoked) is therefore the authority under SLURM, with
# BASH_SOURCE kept only for running this script directly from a shell. Each candidate is
# validated against a marker file, so a wrong guess fails HERE rather than as a confusing
# missing-file error somewhere downstream.
_ocpq_resolve_project_dir() {
  local cand
  for cand in "${SLURM_SUBMIT_DIR:-}" "${SLURM_SUBMIT_DIR:-}/.." \
              "$(dirname "${BASH_SOURCE[0]}")" "$(dirname "${BASH_SOURCE[0]}")/.."; do
    [ -n "$cand" ] || continue
    [ -d "$cand" ] || continue
    if [ -f "$cand/src/eval_testset.py" ]; then (cd "$cand" && pwd); return 0; fi
  done
  return 1
}
if ! PROJECT_DIR="$(_ocpq_resolve_project_dir)"; then
  echo "FATAL: could not locate the NLxOCPQ repo root (looked for src/eval_testset.py)." >&2
  echo "       SLURM_SUBMIT_DIR = ${SLURM_SUBMIT_DIR:-<unset>}" >&2
  echo "       BASH_SOURCE[0]   = ${BASH_SOURCE[0]}" >&2
  echo "       Submit from the repo root: sbatch slurm/<script>.sh" >&2
  exit 1
fi
SCRIPT_DIR="$PROJECT_DIR/slurm"
cd "$PROJECT_DIR"

module purge
module load GCC/13.3.0
module load CUDA/12.4.0
module load Python/3.12.3

unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER
unset PYTHONHOME PYTHONPATH

# Same stack as the fine-tuning runs, so the adapters are loaded by what wrote them.
# A conda env, not the old $HOME/envs/nlxocpq-venv virtualenv.
source "$HOME/miniforge3/etc/profile.d/conda.sh"
# The eval environment is a clone of the fine-tuning env plus scikit-learn and openai,
# which the eval path needs and training does not. Built by scripts/make_eval_env.sh, which
# verifies no package shared with training changed version. Falls back to the training
# env only if you have installed those two into it yourself.
conda activate "${OCPQ_EVAL_ENV:-nlxocpq-eval-v5}"
export LD_LIBRARY_PATH="/cvmfs/software.hpc.rwth.de/Linux/RH8/x86_64/intel/skylake_avx512/software/intel-compilers/2024.2.0/compiler/2024.2/lib:${LD_LIBRARY_PATH:-}"

if [ ! -f "$PROJECT_DIR/src/check_eval_deps.py" ]; then
  echo "FATAL: $PROJECT_DIR/src/check_eval_deps.py not found — copy the current NLxOCPQ files to the cluster." >&2
  exit 1
fi
python "$PROJECT_DIR/src/check_eval_deps.py" --verbose || exit 1

# SLURM does not source ~/.bashrc — load the token explicitly.
[ -f "$HOME/.hf_token" ] && export HF_TOKEN="$(cat "$HOME/.hf_token")"

if [ -z "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN not set — ensure HF provider runs are disabled or token provided in config."
fi

# Offline by design, as in the training jobs: a multi-day matrix must not be able to die on a hub
# outage or rate limit partway through. Requires the cache to be populated first:
#     bash scripts/prefetch_models.sh && VERIFY=1 bash scripts/prefetch_models.sh
# Set OCPQ_ALLOW_HUB=1 to disable if a model is genuinely missing from the cache.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
if [ "${OCPQ_ALLOW_HUB:-0}" != "1" ]; then
  export HF_HUB_OFFLINE=1
fi

# Keep ocpq_cli scratch on node-local storage. Correctness does not depend on it (every
# invocation gets its own mkdtemp), but 24 concurrent tasks writing multi-hundred-MB exports
# to a shared filesystem is a throughput and quota problem.
export OCPQ_CLI_SCRATCH_DIR="${OCPQ_CLI_SCRATCH_DIR:-${TMPDIR:-/tmp}/ocpq-$SLURM_JOB_ID-${SLURM_ARRAY_TASK_ID:-0}}"
mkdir -p "$OCPQ_CLI_SCRATCH_DIR"
trap 'rm -rf "$OCPQ_CLI_SCRATCH_DIR"' EXIT

# The full schema block reaches 10,493 estimated tokens (angular_github_commits_ocel.xml). The
# old 3500 default silently dropped sections for that log and for bpic2017, contradicting the
# "every model always receives the complete schema" design.
export OCPQ_SCHEMA_TOKEN_BUDGET="${OCPQ_SCHEMA_TOKEN_BUDGET:-17000}"


echo "Starting arity predictor gate at: $(date)"
echo "Python: $(which python)"; python --version

set -e
python -u "$PROJECT_DIR/src/arity_predictor_probe.py"     --config "$PROJECT_DIR/configs/eval_config.json"     --model-idx 1     --out "$PROJECT_DIR/eval_runs/arity_probe_$(date +%Y%m%d).json"     "$@"     2>&1 | tee "logs/nlxocpq-arityprobe-${SLURM_JOB_ID:-local}.log"
rc=${PIPESTATUS[0]:-0}
echo "Arity probe exit code: $rc"
exit $rc
