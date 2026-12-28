#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
VENV_PYTHON="${REPO_ROOT}/.venv/bin/python"

if [[ ! -x "${VENV_PYTHON}" ]]; then
    echo "[Izvor] Virtual environment not found at \"${VENV_PYTHON}\"." >&2
    echo "[Izvor] Create it first:" >&2
    echo "    python3 -m venv .venv" >&2
    echo "    .venv/bin/pip install -r requirements.txt" >&2
    exit 1
fi

exec "${VENV_PYTHON}" -u "${REPO_ROOT}/scripts/start_server.py" "$@"
