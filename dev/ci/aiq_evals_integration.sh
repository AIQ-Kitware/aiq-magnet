#!/usr/bin/env bash
# MAGNET <-> aiq-magnet-evals integration (aiq-magnet-evals integration plan M10).
#
# Installs MAGNET (with HELM) and the published aiq-magnet-evals release;
# checks out the matching source for constraints, Dockerfiles and fixtures,
# builds Inspect and OLMo Eval workers at their verified pins, an Inspect worker
# with `openai`, and a portable MAGNET environment for the Docker test, and runs
# the integration tests with MAGNET_REQUIRE_AIQ_EVALS=1: a missing engine,
# worker, tmux, Docker, or infer-stack fails the job instead of skipping it.
# Real infer-stack leases use its null serving backend (no GPU).
#
# Usage (repository root): dev/ci/aiq_evals_integration.sh [WORK_DIR]
#   AIQ_MAGNET_EVALS_REPO / AIQ_MAGNET_EVALS_REV select the evaluator revision;
#   AIQ_MAGNET_EVALS_VERSION selects the PyPI release matching that revision.
#   AIQ_MAGNET_EVALS_NATIVE_REV pins the evaluator source for the native Inspect test.
#   AIQ_MAGNET_EVALS_DIR uses an existing checkout and installs it editable.
set -euo pipefail
WORK=${1:-${RUNNER_TEMP:-/tmp}/magnet-aiq-evals}
EVALS_REPO=${AIQ_MAGNET_EVALS_REPO:-https://github.com/AIQ-Kitware/aiq-magnet-evals.git}
INFER_REPO=${INFER_STACK_REPO:-https://github.com/AIQ-Kitware/infer_stack.git}
OLMO_REPO=${OLMO_REPO:-https://github.com/allenai/olmo-eval.git}
OLMO_REV=73ade80e24f796af55caeb8fd7b75a7f3fd607fd
mkdir -p "$WORK"

retry() {  # bounded retries: installation is the external step
  for attempt in 1 2 3; do
    "$@" && return 0
    [ "$attempt" = 3 ] && { echo "external: failed 3 times: $*" >&2; return 1; }
    sleep $((attempt * 10))
  done
}

EVALS=${AIQ_MAGNET_EVALS_DIR:-$WORK/aiq-magnet-evals}
if [ -z "${AIQ_MAGNET_EVALS_DIR:-}" ]; then
  REV=${AIQ_MAGNET_EVALS_REV:?set AIQ_MAGNET_EVALS_REV to the aiq-magnet-evals revision under test}
  [ -d "$EVALS/.git" ] || retry git clone -q "$EVALS_REPO" "$EVALS"
  git -C "$EVALS" checkout -q "$REV"
  EVALS_VERSION=${AIQ_MAGNET_EVALS_VERSION:?set AIQ_MAGNET_EVALS_VERSION to the published release matching AIQ_MAGNET_EVALS_REV}
  # Catch an accidental mismatch before installing workers. The source is used
  # for integration fixtures and must describe the same released package.
  python - "$EVALS/pyproject.toml" "$EVALS_VERSION" <<'PY_VERSION'
import sys, tomllib
with open(sys.argv[1], 'rb') as file:
    version = tomllib.load(file)['project']['version']
if version != sys.argv[2]:
    raise SystemExit(f'evaluator checkout version {version!r} does not match {sys.argv[2]!r}')
PY_VERSION
  EVALS_INSTALL=("aiq-magnet-evals==$EVALS_VERSION")
  INSPECT_INSTALL=("aiq-magnet-evals[inspect]==$EVALS_VERSION")
else
  EVALS_INSTALL=(-e "$EVALS")
  INSPECT_INSTALL=(-e "$EVALS[inspect]")
fi

# Scientific serving provenance needs the source compatibility pin, including
# the public run descriptor. A local checkout override supports VM development.
INFER=${INFER_STACK_DIR:-$WORK/infer-stack}
if [ -z "${INFER_STACK_DIR:-}" ]; then
  INFER_REV=${INFER_STACK_REV:?set INFER_STACK_REV to the tested serving revision}
  [ -d "$INFER/.git" ] || retry git clone -q "$INFER_REPO" "$INFER"
  git -C "$INFER" checkout -q "$INFER_REV"
fi

# MAGNET, its HELM extra, and aiq-magnet-evals; this is also the HELM worker.
uv venv -q --python 3.12 "$WORK/magnet"
retry uv pip install -q --python "$WORK/magnet/bin/python" \
  -c "$EVALS/dev/environments/phase1/helm-py312-constraints.txt" \
  "${EVALS_INSTALL[@]}" -e "$INFER" -e ./packages/aiq-magnet-theory -e '.[tests,helm,leasing,aiq-magnet-evals]' 'crfm-helm==0.5.14'

# Inspect worker at the verified pin.
uv venv -q --python 3.11 "$WORK/inspect"
retry uv pip install -q --python "$WORK/inspect/bin/python" \
  -c "$EVALS/dev/environments/phase1/inspect-py311-constraints.txt" "${INSPECT_INSTALL[@]}"

# Inspect with `openai` (outside the verified pin set): the real-lease test
# drives Inspect's openai provider for a primary and a separately leased grader.
uv venv -q --python 3.11 "$WORK/inspect-openai"
retry uv pip install -q --python "$WORK/inspect-openai/bin/python" \
  -c "$EVALS/dev/environments/phase1/inspect-py311-constraints.txt" "${INSPECT_INSTALL[@]}" openai

# OLMo Eval worker: isolated checkout synced from its upstream lock.
# This worker also runs in a minimal Ubuntu container. Use a portable
# uv-managed Python rather than the GitHub runner's system-linked interpreter.
OLMO=$WORK/olmo-eval
[ -d "$OLMO/.git" ] || retry git clone -q "$OLMO_REPO" "$OLMO"
git -C "$OLMO" checkout -q "$OLMO_REV"
(cd "$OLMO" && retry uv sync -q --frozen --no-default-groups --extra litellm --extra agents --managed-python --python 3.12)

# A MAGNET environment on a uv-managed Python, usable inside ubuntu:24.04.
uv venv -q --python 3.13 --python-preference only-managed "$WORK/magnet-container"
retry uv pip install -q --python "$WORK/magnet-container/bin/python" \
  "${EVALS_INSTALL[@]}" -e ./packages/aiq-magnet-theory -e '.[tests,aiq-magnet-evals]'
retry docker pull -q ubuntu:24.04
# Extend the pinned evaluator image with the native scoring runtime's
# OpenMP library. Keep the upstream git/provenance setup intact.
{
  cat "$EVALS/dev/environments/worker-container.Dockerfile"
  printf '\nRUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*\n'
} > "$WORK/worker-container.Dockerfile"
retry docker build -q --build-arg BASE_IMAGE=ubuntu:24.04 \
  --iidfile "$WORK/worker-container.iid" \
  -f "$WORK/worker-container.Dockerfile" "$EVALS/dev/environments"

run_integration_tests() {
  MAGNET_REQUIRE_AIQ_EVALS=1 \
  MAGNET_TEST_DOCKER=1 \
  MAGNET_TEST_CONTAINER_VENV="$WORK/magnet-container" \
  MAGNET_TEST_CONTAINER_IMAGE="$(cat "$WORK/worker-container.iid")" \
  AIQ_EVALS_REPO="$EVALS" \
  AIQ_EVALS_HELM_PYTHON="$WORK/magnet/bin/python" \
  AIQ_EVALS_INSPECT_PYTHON="$WORK/inspect/bin/python" \
  AIQ_EVALS_INSPECT_OPENAI_PYTHON="$WORK/inspect-openai/bin/python" \
  AIQ_EVALS_OLMO_PYTHON="$OLMO/.venv/bin/python" \
  PATH="$WORK/magnet/bin:$PATH" \
    "$WORK/magnet/bin/python" -m pytest -q -p no:cacheprovider "$@"
}

run_integration_tests \
    tests/test_aiq_evals_integration.py tests/test_aiq_evals_examples.py \
    tests/test_aiq_evals_container.py tests/test_aiq_evals_lease.py \
    tests/test_aiq_evals_offline_planning.py

# Keep the preceding compatibility tests on the released evaluator. The
# native Inspect slice uses the pinned source with the same worker environment.
NATIVE_EVALS="$EVALS"
if [ -z "${AIQ_MAGNET_EVALS_DIR:-}" ]; then
  NATIVE_REV=${AIQ_MAGNET_EVALS_NATIVE_REV:?set AIQ_MAGNET_EVALS_NATIVE_REV to a revision with native Inspect requests}
  NATIVE_EVALS="$WORK/aiq-magnet-evals-native"
  if ! git -C "$EVALS" cat-file -e "$NATIVE_REV^{commit}"; then
    retry git -C "$EVALS" fetch -q "$EVALS_REPO" "$NATIVE_REV"
  fi
  if [ -e "$NATIVE_EVALS/.git" ]; then
    git -C "$NATIVE_EVALS" checkout -q --detach "$NATIVE_REV"
  else
    git -C "$EVALS" worktree add -q --detach "$(realpath "$NATIVE_EVALS")" "$NATIVE_REV"
  fi
fi
PYTHONPATH="$NATIVE_EVALS${PYTHONPATH:+:$PYTHONPATH}" \
  run_integration_tests tests/test_aiq_evals_native_inspect.py
