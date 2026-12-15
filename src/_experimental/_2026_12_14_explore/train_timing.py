"""Step E1-E3.6: time a method's training command for 10 minutes or 200 iterations.

Usage: python train_timing.py <log> <pidfile> <cwd> -- <command ...>
Starts the command in its own session (stdout+stderr to <log>), records its PID,
reads the tqdm progress of the training loop from the log ("n/N [mm:ss<"),
and stops the whole process tree with psutil (rule 7) when 200 iterations are
done or 600 s have passed since the start, whichever comes first.
Time per iteration = (tqdm elapsed at the last reading - at the first reading)
/ (iterations between them), so the start-up and the first batch are excluded.
Prints one line: TIMING n_first t_first n_last t_last s_per_it wall_s.
"""
import re
import subprocess
import sys
import time

import psutil

log, pidfile, cwd = sys.argv[1:4]
cmd = sys.argv[sys.argv.index("--") + 1:]
pat = re.compile(r"(\d+)/(\d+) \[(?:(\d+):)?(\d+):(\d+)<")
t0 = time.time()
with open(log, "w") as f:
    p = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
open(pidfile, "w").write(str(p.pid))
first = last = None
while p.poll() is None and time.time() - t0 < 600:
    time.sleep(5)
    text = open(log, errors="replace").read().replace("\r", "\n")
    for m in pat.finditer(text):
        n = int(m.group(1))
        t = int(m.group(3) or 0) * 3600 + int(m.group(4)) * 60 + int(m.group(5))
        if n >= 1 and first is None:
            first = (n, t)
        if n >= 1:
            last = (n, t)
    if last and last[0] >= 200:
        break
wall = time.time() - t0
proc = psutil.Process(p.pid) if p.poll() is None else None
if proc:
    procs = proc.children(recursive=True) + [proc]
    for c in procs:
        try:
            c.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(procs, timeout=30)
    for c in alive:
        c.kill()
rate = (last[1] - first[1]) / (last[0] - first[0]) if first and last and last[0] > first[0] else float("nan")
print("TIMING", first, last, f"s_per_it {rate:.3f}", f"wall {wall:.0f}", "exit", p.poll())
