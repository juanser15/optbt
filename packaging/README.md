# optbt: S&P options backtester

1. Install Python 3.11 or newer.
2. In this folder run `python start.py`. The first run installs the libraries; then the browser opens by itself.
3. Systematic > Intraday & weekly: pick a starting structure, change anything, press Run. Every run is kept and can be compared.
   Run sweep tries many versions at once; click a row to load it. Your own signals go in data/market/signals (see the note there).

Data inside: SPX same-day options every minute (Dec 9 2025 to Sep 3 2026, real bid/ask) SPX hourly history since April 2013 (from trades),
and SPX hourly real bid/ask from June 2012 to August 2023, weekly/daily and monthly expiries.
See structures.md for how prices are built and checked. The data is licensed: keep this folder private.
