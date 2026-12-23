#!/usr/bin/env bash
# Replit entry point: install once, then serve the web front. Uses data/hourly, data/market, data/minute and data/cboe when they are there;
# the "Load data" card also works. The site asks for a password: the Secret OPTBT_PASSWORD, or one made on the first run and kept in data/app-password.txt.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
[ -x "$PWD/bin/rclone" ] && export RCLONE_BIN="$PWD/bin/rclone"
python -c "import numpy, pandas, pyarrow, duckdb, numba, scipy, zstandard, fastapi, uvicorn, databento, yaml, matplotlib" 2>/dev/null || python -m pip install -q "numpy" "pandas>=2.2,<3" pyarrow duckdb numba scipy zstandard fastapi uvicorn databento pyyaml matplotlib
mkdir -p data runs
if [ -z "$OPTBT_PASSWORD" ]; then
  [ -s data/app-password.txt ] || python -c "import secrets; print(secrets.token_urlsafe(9))" > data/app-password.txt
  export OPTBT_PASSWORD="$(cat data/app-password.txt)"
  echo "Password for the page: $OPTBT_PASSWORD   (also in data/app-password.txt)"
fi
A=(--data data --st-runs runs/st)
for k in hourly market minute cboe; do [ -d "data/$k" ] && A+=("--$k" "data/$k"); done
exec python -W ignore -m optbt.cli web --host 0.0.0.0 --port "${PORT:-8000}" "${A[@]}"
