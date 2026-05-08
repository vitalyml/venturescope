#!/usr/bin/env bash
# Throttle: skip if last run was less than 30 seconds ago
STAMP_FILE="${TMPDIR:-/tmp}/crg_venturescope_last"
NOW=$(date +%s)

if [ -f "$STAMP_FILE" ]; then
    LAST=$(cat "$STAMP_FILE" 2>/dev/null || echo 0)
    if (( NOW - LAST < 30 )); then
        exit 0
    fi
fi

echo "$NOW" > "$STAMP_FILE"
code-review-graph update
