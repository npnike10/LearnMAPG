#!/usr/bin/env bash
# Run from a working EPyMARL environment. Keep its Python and PyTorch build.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Workspaces give each set of dependencies a private location in the main checkout.
venv=${1:-results/tuning/venv}
py="$venv/bin/python"
if [[ ! -x "$py" ]]; then
    python - <<'PY'
import sys
try:
    import torch, sacred, smaclite, gym_multigrid
except ImportError as exc:
    sys.exit(f"Activate your working EPyMARL environment first ({exc}).")
PY
    python -m venv --system-site-packages "$venv"
fi
"$py" -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix else "Expected a tuning venv")'

# Older bundled pip can misread duplicate package metadata in inherited conda environments.
"$py" -m pip install "pip>=26.0.1"
"$py" -m pip install -r tuning/requirements.txt -r requirements-pogema.txt \
    -r requirements-jumanji.txt -r requirements-smax.txt
# Toolbox declares a different, unpinned POGEMA source. Only its map generator is used.
"$py" -m pip install --no-deps -r requirements-pogema-toolbox.txt

JAX_PLATFORMS=cpu "$py" - <<'PY'
from importlib import metadata
import json
from pathlib import Path

import torch, sacred, smaclite, gym_multigrid
import lbforaging, rware, vmas, jumanji, optuna, psycopg, wandb
from jumanji.environments.routing.cleaner.generator import RandomGenerator
from jaxmarl.environments.smax import HeuristicEnemySMAX, map_name_to_scenario
from pogema import GridConfig
from pogema_toolbox.generators.random_generator import generate_map

for name, requirements in (("pogema", "pogema"), ("pogema-toolbox", "pogema-toolbox"),
                           ("jaxmarl", "smax")):
    path = Path(f"requirements-{requirements}.txt")
    lines = path.read_text().splitlines()
    pin = next(line for line in lines if line.startswith(name + " @")).rsplit("@", 1)[1]
    source = json.loads(metadata.distribution(name).read_text("direct_url.json") or "{}")
    if source.get("vcs_info", {}).get("commit_id") != pin:
        raise SystemExit(f"{name} does not match {path}")
PY

if [[ $# == 0 && ! -e local.env ]]; then
    cp -n local.env.example local.env
    echo "Set WANDB_ENTITY in local.env before launching."
fi
echo "Tuning environment ready."
if [[ $# == 0 ]]; then
    echo "source $venv/bin/activate && source local.env"
fi
