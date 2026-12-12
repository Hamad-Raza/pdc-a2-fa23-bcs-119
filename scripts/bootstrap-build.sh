#!/usr/bin/env bash
set -eu
: "${WORKSPACE:?Jenkins must provide WORKSPACE}"
cd "$WORKSPACE"
CI_PYTHON="${CI_PYTHON:-/opt/pdc-a2/venv/bin/python}"
export PATH="$(dirname "$CI_PYTHON"):$PATH"
ACTION=bootstrap
if [ -f .runtime/pending-run.json ]; then
    ACTION=resume
fi
exec flock "${PDC_TRAINING_LOCK:-/var/lib/jenkins/pdc-a2-kaggle.lock}" "$CI_PYTHON" scripts/pipeline.py "$ACTION"
