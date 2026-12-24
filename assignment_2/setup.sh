#!/bin/sh
# creates an isolated environment in ./.venv
cd "$(dirname "$0")" || exit 1
python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -r requirements.txt && echo "OK. Activate: source .venv/bin/activate"
