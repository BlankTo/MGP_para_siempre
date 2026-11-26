#!/usr/bin/env bash
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
LOG=runs/queue.log
STUDIES="${*:-study6 study_workspace study8 study5 study3 study1 study4 study2}"
for s in $STUDIES; do
    echo "$(date '+%Y-%m-%d %H:%M:%S') queue start $s" >> "$LOG"
    "$PY" "scripts/experiments/$s.py" >> "runs/$s.log" 2>&1
    echo "$(date '+%Y-%m-%d %H:%M:%S') queue end $s exit=$?" >> "$LOG"
done
echo "$(date '+%Y-%m-%d %H:%M:%S') queue done" >> "$LOG"
