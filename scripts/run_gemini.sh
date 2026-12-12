#!/bin/bash
# Run the experiment against a Gemini model through its OpenAI-compatible endpoint,
# detached from any terminal:
#
#   setsid nohup scripts/run_gemini.sh <model> <out dir> [run_pilot args] > logs/<name>.out 2>&1 < /dev/null &
#
# The key is read from GEMINI_API_KEY in .env (git-ignored) and is never printed.
# Runs the endpoint check first. Resumable: finished episodes are skipped.
# Uses the `multiagent` conda env if scripts/cluster.env exists, else `python`.
set -uo pipefail
MODEL=${1:?usage: run_gemini.sh <model> <out dir> [run_pilot args]}
OUT=${2:?usage: run_gemini.sh <model> <out dir> [run_pilot args]}
shift 2
cd "$(dirname "$0")/.."
set -a; source .env; set +a
export PILOT_API_KEY=${GEMINI_API_KEY:?GEMINI_API_KEY is not set in .env}
export PILOT_MODEL=$MODEL
export PILOT_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
export PILOT_MAX_RETRIES=${PILOT_MAX_RETRIES:-6}
export PILOT_EXTRA_BODY=${PILOT_EXTRA_BODY:-'{"extra_body": {"google": {"thinking_config": {"include_thoughts": true}}}}'}
PY=python
if [ -f scripts/cluster.env ]; then
    source scripts/cluster.env
    PY="$CONDA_BASE/envs/multiagent/bin/python"
fi

echo "$(date)  $MODEL -> $OUT"
if ! "$PY" -m pilot.check_endpoint; then
    echo "$(date)  endpoint check FAILED; stopping before any episode"
    exit 1
fi
"$PY" -m pilot.run_pilot --out "$OUT" "$@"
status=$?
echo "$(date)  finished with exit code $status (0 = every episode completed)"
exit $status
