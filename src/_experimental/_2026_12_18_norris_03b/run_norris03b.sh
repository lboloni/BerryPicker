#!/bin/bash
# run_norris.sh (PLAN-Norris-2026-12-17; the run_norris.sh of 2026-12-09 for driver03b.py): starts driver03.py in
# "screen -S norris03b" with the thread limits of rule 10, and writes the PID of the driver to
# <work>/pids/driver.pid. If the driver ends with a status other than 0, waits 60 seconds and
# starts it again, at most 5 times without a unit finishing in between.
#
# Restarting by hand after a reboot:  cd <work> && <new>/run_norris.sh
# Arguments are passed to the driver (e.g. --no-git). NORRIS_WORK overrides <work>.
NEW="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${NORRIS_WORK:-$HOME/WORK/our_papers/paper-RAS2027-ProprioTransfer/build/norris_03b}"
PYTHON="$HOME/WORK/BerryPicker/vm/berrypickervenv/bin/python"

if [ "$1" != "--inside" ]; then
    mkdir -p "$WORK/pids" "$WORK/logs"
    exec screen -dmS norris03b bash "$NEW/run_norris03b.sh" --inside "$@"
fi
shift

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
done_units() { grep -c '"event": "done"' "$WORK/ledger.jsonl" 2>/dev/null || echo 0; }

restarts=0
while true; do
    before=$(done_units)
    "$PYTHON" "$NEW/driver03b.py" "$@" >> "$WORK/logs/driver.log" 2>&1 &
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
