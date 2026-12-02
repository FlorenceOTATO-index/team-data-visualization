#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
if [ ! -f .venv/.requirements-ready ] || [ requirements.txt -nt .venv/.requirements-ready ]; then
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.requirements-ready
fi
exec .venv/bin/python -m streamlit run app.py "$@"
