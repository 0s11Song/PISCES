#!/usr/bin/env bash
set -euo pipefail
wheel_dir=$(cd -- "$(dirname -- "$0")" && pwd)
pipeline=/opt/pisces/pipeline
# Offline wheels are optional external build inputs, not repository artifacts.
if compgen -G "$wheel_dir/*.whl" > /dev/null; then
    (cd "$wheel_dir" && sha256sum -c SHA256SUMS)
    python3 -m pip install --no-index --find-links "$wheel_dir" --no-cache-dir --no-compile \
        -r "$pipeline/models/requirements.txt" psutil==7.2.2
else
    python3 -m pip install --no-cache-dir --no-compile \
        -r "$pipeline/models/requirements.txt" psutil==7.2.2
fi
PYTHONPATH="$pipeline" python3 - <<'PY'
import json
from singlepulse_astroflow import ONNX_MODEL, OnnxAstroFlow

scorer = OnnxAstroFlow(ONNX_MODEL, 1)
assert scorer.model_sha256 == json.loads(ONNX_MODEL.with_suffix('.json').read_text())['sha256_onnx']
assert scorer.session.get_providers() == ['CPUExecutionProvider']
PY
