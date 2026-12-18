#!/bin/bash
# run_norris04.sh (PLAN-Norris-2026-12-18-Weekend, section 7.3): starts the GPU track, driver04.py, in
# "screen -S norris04-gpu" with the thread limits of RULES-Norris rule 11, and writes the PID of the driver to
# <work>/pids/driver.pid. If the driver ends with a status other than 0, waits 60 seconds and starts it again, at
# most 5 times without a unit finishing in between. Can be run again after any interruption.
# (The CPU track, cpu_track.py in "screen -S norris04-cpu", is started by this script once it exists.)
#
# Arguments are passed to the driver (e.g. --no-git). NORRIS_WORK overrides <work>.
NEW="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${NORRIS_WORK:-$HOME/WORK/our_papers/paper-RAS2027-ProprioTransfer/build/norris_04}"
PYTHON="$HOME/WORK/BerryPicker/vm/berrypickervenv/bin/python"

if [ "$1" != "--inside" ]; then
    mkdir -p "$WORK/pids" "$WORK/logs"
    screen -ls | grep -q "norris04-gpu" || screen -dmS norris04-gpu bash "$NEW/run_norris04.sh" --inside "$@"
    if [ -f "$NEW/cpu_track.py" ] && ! screen -ls | grep -q "norris04-cpu"; then
        screen -dmS norris04-cpu bash -c "OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
            '$PYTHON' '$NEW/cpu_track.py' >> '$WORK/logs/cpu_track.log' 2>&1 & echo \$! > '$WORK/pids/cpu_track.pid'; wait"
    fi
    exit 0
fi
shift

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
done_units() { grep -c '"event": "done"' "$WORK/ledger.jsonl" 2>/dev/null || echo 0; }

restarts=0
while true; do
    before=$(done_units)
    "$PYTHON" "$NEW/driver04.py" "$@" >> "$WORK/logs/driver.log" 2>&1 &
    echo $! > "$WORK/pids/driver.pid"
    wait $!
    status=$?
    echo "$(date -Is) driver exit $status" >> "$WORK/logs/driver.log"
    [ "$status" -eq 0 ] && break
    grep -q "WAITING FOR A PERSON" <(tail -3 "$WORK/logs/driver.log") && break
    [ "$(done_units)" -gt "$before" ] && restarts=0 || restarts=$((restarts + 1))
    [ "$restarts" -ge 5 ] && { echo "$(date -Is) 5 restarts without a finished unit: stop" >> "$WORK/logs/driver.log"; break; }
    sleep 60
done
rm -f "$WORK/pids/driver.pid"
