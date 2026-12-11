#!/usr/bin/env bash
# Run a command with a wall-clock limit while sampling GPU memory every 3 s.
# Usage: run_logged.sh <name> <timeout_seconds> <command...>
# Writes <runs>/<name>.log (stdout), .err (stderr + /usr/bin/time -v), .gpu (samples).
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="${RUNS_DIR:-$HERE/../runs}"
name="$1"; limit="$2"; shift 2
mkdir -p "$RUNS"
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "baseline_mib=$base" > "$RUNS/$name.gpu"
/usr/bin/time -v timeout "$limit" "$@" > "$RUNS/$name.log" 2> "$RUNS/$name.err" &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
    total=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr '\n' ';')
    echo "t=$(date +%s) total_mib=$total compute_apps=$apps" >> "$RUNS/$name.gpu"
    sleep 3
done
wait "$pid"; status=$?
peak=$(grep -o 'total_mib=[0-9]*' "$RUNS/$name.gpu" | cut -d= -f2 | sort -n | tail -1)
echo "exit=$status baseline_mib=$base peak_total_mib=${peak:-NA} delta_mib=$(( ${peak:-$base} - base ))"
grep -E "Elapsed \(wall clock\)|Maximum resident" "$RUNS/$name.err"
exit "$status"
