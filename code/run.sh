#!/usr/bin/env bash
# Runs a project script with the project's Python.
# Set NEUROREHAB_PY to choose the interpreter (default: python3 on PATH).
PY="${NEUROREHAB_PY:-python3}"
# On machines whose conda libstdc++ is too old for liblsl, preload the system one.
if [ -f /usr/lib/x86_64-linux-gnu/libstdc++.so.6 ]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
fi
exec "$PY" "$@"
