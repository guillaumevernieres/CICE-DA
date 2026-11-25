#!/bin/bash
# run_in.sh <dir> <log> <command...>: run a command in a directory, output to a log there
dir=$1; log=$2; shift 2
cd "$dir" || exit 1
"$@" > "$log" 2>&1
status=$?
echo "run_in.sh: exit status $status" >> "$log"
tail -5 "$log"
exit $status
