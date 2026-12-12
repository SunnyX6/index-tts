#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export UV_PROJECT_ENVIRONMENT="${SCRIPT_DIR}/py311"
uv sync --locked --python 3.11 --inexact
exec "${UV_PROJECT_ENVIRONMENT}/bin/python" "${SCRIPT_DIR}/main.py" "$@"
