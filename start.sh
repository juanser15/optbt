#!/usr/bin/env bash
# Replit entry point: install once, then serve the web front. Data is loaded on demand from the page
# ("Load data") into ./data; nothing is stored in the repo.
set -e
python -c "import optbt.web, fastapi, databento" 2>/dev/null || pip install -q -e ".[web]"
exec python -m optbt.cli web --host 0.0.0.0 --port "${PORT:-8000}" --data data
