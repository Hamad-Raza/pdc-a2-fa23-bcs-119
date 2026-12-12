#!/usr/bin/env bash
set -eu
# Do not enable shell tracing: Jenkins injects credentials as environment variables.
# Create this venv once during server setup; the job should not install on every push.
: "${WORKSPACE:?Jenkins must provide WORKSPACE}"
cd "$WORKSPACE"
CI_PYTHON="${CI_PYTHON:-$WORKSPACE/.venv-ci/bin/python}"
if [ ! -x "$CI_PYTHON" ]; then
    printf '%s\n' 'Missing CI Python. Follow docs/JENKINS.md to prepare .venv-ci.' >&2
    exit 1
fi
export PATH="$(dirname "$CI_PYTHON"):$PATH"
# A source-only push does not need the GPU/checkpoint lock.
if "$CI_PYTHON" scripts/pipeline.py batch-check; then
    :
else
    status=$?
    if [ "$status" -eq 3 ]; then
        exit 0
    fi
    exit "$status"
fi
# Share one lock with the bootstrap job so the Kaggle kernel/checkpoint stay serial.
exec flock "${PDC_TRAINING_LOCK:-/var/lib/jenkins/pdc-a2-kaggle.lock}" "$CI_PYTHON" scripts/pipeline.py run
