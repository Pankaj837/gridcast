#!/bin/bash
# Rebuilds everything from the public data: download (about 140 MB), clean, forecasts, battery, India case, results.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=${PY:-python}
$PY -m src.gridcast.data
$PY -m src.gridcast.clean
$PY -m src.gridcast.forecast
$PY -m src.gridcast.countries
$PY -m src.gridcast.battery
$PY -m src.gridcast.battery sensitivity
$PY -m src.gridcast.india
$PY -m src.gridcast.bundle
$PY -m src.gridcast.make_results
$PY -m pytest -q
