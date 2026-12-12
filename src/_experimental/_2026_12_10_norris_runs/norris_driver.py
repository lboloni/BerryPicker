"""norris_driver.py (PLAN-Norris-2026-12-09, W10, section 6): runs the units of the phases 3-14,
in order, records them in a ledger, and commits PROGRESS-Norris.md and the results after each.

- units.yaml (6.1): written once into <work> by make_units(); never changed afterwards;
- ledger.jsonl (6.2): one line per event; the state of a unit is its last event;
- the loop (6.3), the process tree (6.4), after every unit (6.5), PROGRESS-Norris.md (6.6);
- SETTINGS.yaml (2.3): frozen at the first start; the driver refuses to start if it differs;
- the estimate of the time (W11): every unit has its `stages`; estimates.yaml holds the planned
  hours of each phase; PROGRESS-Norris.md shows done and left per phase after every unit;
- before every push the driver pulls; if the pull changed the plan, it pushes and stops, so that
  the amendment is done first (the authors' rule of 2026-12-09).

A flow unit runs run_selfvp.py with its params file (in <work>/params/); its expected files are
"every stage of the flow finished" (run_selfvp.py --check prints none), plus its expects.

usage: python norris_driver.py [--work DIR] [--no-git] [--once]"""
import argparse
import datetime
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import psutil
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))

PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
PYTHON = str(pathlib.Path.home() / "WORK/BerryPicker/vm/berrypickervenv/bin/python")
FLOWS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows")
DATASETS = HERE.parents[2] / "robot_segmentation" / "datasets"
WORKSPACE = "Norris_02"
NIGHT = FLOWS / "ProprioTransfer_norris_01"
DEMOPACKS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerriPicker_Demopacks/ProprioTransfer")

ALL13 = ["al5d-real", "al5d-oct-sim", "al5d-oct-real", "panda", "g1", "hand", "so101-side", "so101-up",
         "koch-laptop", "koch-phone", "aloha-high", "aloha-low", "ur5"]
EIGHT = ["al5d-real", "al5d-oct-sim", "so101-side", "koch-laptop", "aloha-high", "panda", "g1", "ur5"]
REAL5 = ["al5d-real", "so101-side", "koch-laptop", "panda", "aloha-high"]
CAL6 = REAL5 + ["g1"]
VAE9 = EIGHT + ["hand"]
VT4 = ["g1", "panda", "koch-laptop", "so101-side"]
BGSRC = ["al5d-real", "al5d-oct-sim", "aloha-high", "ur5"]
NINE = [("koch-laptop", "so101-side", "L1"), ("so101-side", "koch-laptop", "L1"), ("al5d-real", "so101-side", "L1"),
        ("so101-side", "al5d-real", "L1"), ("koch-laptop", "al5d-real", "L1"), ("aloha-high", "panda", "L1"),
        ("g1", "panda", "L1"), ("al5d-oct-sim", "so101-side", "L1"), ("al5d-real", "ur5", "L3")]
C2 = [("so101-side", "so101-up"), ("so101-up", "so101-side"), ("koch-laptop", "koch-phone"),
      ("koch-phone", "koch-laptop"), ("aloha-high", "aloha-low"), ("aloha-low", "aloha-high")]
C3 = [("al5d-oct-sim", "al5d-oct-real"), ("al5d-oct-real", "al5d-oct-sim"), ("al5d-oct-sim", "al5d-real"),
      ("al5d-real", "al5d-oct-sim")]
KINDS4 = ["vgg19", "vit", "ft-vgg19", "ft-vit"]
TECHNIQUES = ["segmented", "extended", "exthidden", "background"]
NO_EXTENDED = ["al5d-real", "al5d-oct-sim", "ur5"]          # -extended equals -exthidden (phase 10)
GRID = {"vgg19": [{"epochs": e, "learning_rate": lr} for e in (10, 30, 100) for lr in (0.001, 0.0003)],
        "vit": [{"epochs": e, "learning_rate": lr} for e in (10, 30, 100) for lr in (0.0001, 0.00003)],
        "ft-vgg19": [{"epochs": 30, "learning_rate": lr} for lr in (0.0001, 0.00001)],
        "ft-vit": [{"epochs": 30, "learning_rate": lr} for lr in (0.0001, 0.00001)]}

SETTINGS = {"workspace": WORKSPACE, "seeds": [0, 1, 2], "frame_step": 1, "k_shots": [5, 10, 20, 50, 100, 200, None],
            "regressors": ["mlp", "ridge", "knn"], "regressor_steps": 3000, "latent": 128, "epochs_sp": 10,
            "epochs_vae": 300, "datasets_run": "proprio_transfer_norris"}

FREE_MIB, MAX_GPUS, MIN_DISK_GB = 2000, 4, 50
DEFAULT_BUDGET, MIN_BUDGET, MAX_BUDGET = 240, 60, 720
ESTIMATE = "The estimate of the time"
DRIVER_SECTIONS = ["Now", ESTIMATE, "Gates", "Units", "Headlines", "Failures and skipped units"]
FINAL = {"done", "skipped", "skipped-dependency"}
CLOSED = {"skipped", "skipped-dependency"}
ESTIMATES = HERE / "estimates.yaml"
PLAN = "design/PLAN-Norris-2026-12-09.md"
PENDING = "pending: "                 # the prefix of a stage line of run_selfvp.py --check


def main_level(name):
    return "L3" if name.startswith("ur5") else "L1"


# ---- 6.1 the units

class Units:
    """make_units(): the units of the phases, in the order of the tiers (10, 9, 11 in tier 2)"""

    def __init__(self, work, out, settings):
        self.work, self.out, self.s, self.units = pathlib.Path(work), pathlib.Path(out), settings, []

    def add(self, name, phase, tier, command, kind="script", needs=(), needs_gate=(), expects=(), budget=None,
            requires_path=None):
        self.units.append({"name": name, "phase": phase, "tier": tier, "kind": kind, "command": list(command),
                           "needs": list(needs), "needs_gate": list(needs_gate), "expects": list(expects),
                           "budget_minutes": budget, "requires_path": requires_path})
        return name

    def script(self, script, *args):
        return [PYTHON, str(HERE / script), *map(str, args)]

    def flow(self, name, phase, tier, params, needs=(), needs_gate=()):
        """a flow unit: its params file, written now; recipes from calibration.yaml after phase 5"""
        p = {"flow_name": self.s["workspace"], "datasets_run": self.s["datasets_run"], "seeds": self.s["seeds"],
             "k_shots": self.s["k_shots"], "frame_step": self.s["frame_step"], "epochs_sp": self.s["epochs_sp"],
             "epochs_vae": self.s["epochs_vae"], "regressors": self.s["regressors"],
             "regressor_steps": self.s["regressor_steps"], "selection": True}
        if phase > 5:
            p["recipes_file"] = str(self.out / "calibration.yaml")
        p.update(params)
        path = self.work / "params" / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        yaml.safe_dump(p, open(path, "w"), sort_keys=False)
        return self.add(name, phase, tier, [PYTHON, str(HERE / "run_selfvp.py"), str(path)], "flow", needs, needs_gate)

    def gd(self, *configs):
        return [f"GD:{c}" for c in configs]

    def make(self):
        workspace, out = FLOWS / self.s["workspace"], self.out
        # phase 3: the night's results
        night = out / "night"
        for script in ("per_dimension.py", "analyze_latents.py"):
            self.add(f"p3-night-{script[:-3]}", 3, 1, self.script(script, NIGHT, night), requires_path=str(NIGHT))
        self.add("p3-night-distance", 3, 1, self.script("distance.py", NIGHT, night / "distance", "a"),
                 requires_path=str(NIGHT))
        # phase 4: the datasets
        builds = []
        for config in EIGHT:
            for technique in TECHNIQUES:
                builds.append(self.add(f"p4-build-{config}-{technique}", 4, 1,
                                       [PYTHON, str(DATASETS / "build_datasets.py"), config, technique]))
        builds.append(self.add("p4-stl10", 4, 1, [PYTHON, str(DATASETS / "build_stl10.py")]))
        self.add("p4-contact-sheets", 4, 1, [PYTHON, str(DATASETS / "contact_sheets.py"), out / "datasets"],
                 needs=builds, expects=[out / "datasets" / "contact_sheet_compare.pdf"])
        self.add("p4-checks", 4, 1, [PYTHON, str(DATASETS / "check_datasets.py"), out / "datasets"],
                 needs=builds, expects=[out / "datasets" / "checks.yaml"])
        # phase 5: the calibration
        cal = [self.flow(f"p5-calibration-{c}", 5, 1, {"configs": [c], "levels": ["L1"], "seeds": [0],
                                                       "r1": ["vgg19", "vit"], "calibration": GRID}) for c in CAL6]
        calibrate = self.add("p5-calibrate", 5, 1, self.script("calibrate.py", workspace, out), needs=cal,
                             expects=[out / "calibration.yaml"])
        # phase 6: the methods on the original frames
        own = [self.flow(f"p6-own-{c}", 6, 1, {"configs": [c], "levels": None, "encoders": ["vgg19", "vit"],
                                                "r1": ["vgg19", "vit"]}, needs=[calibrate]) for c in ALL13]
        own += [self.flow(f"p6-ft-b4-{c}", 6, 1, {"configs": [c], "levels": [main_level(c)], "encoders": KINDS4,
                                                   "b4": [c]}, needs=[calibrate]) for c in EIGHT]
        own += [self.flow(f"p6-generic-{c}", 6, 1, {"configs": [c], "levels": [main_level(c)], "generic": [c]},
                          needs=[calibrate]) for c in EIGHT]
        choose = self.add("p6-choose-own", 6, 1, self.script("choose_own.py", workspace, out), needs=own,
                          expects=[out / "own_encoder.yaml"])
        g1 = self.add("p6-gate-G1", 6, 1, self.script("gates.py", workspace, out), needs=[choose],
                      expects=[out / "GATES.yaml"])
        self.add("p6-report", 6, 1, self.script("report_norris.py", workspace, out), needs=[g1],
                 expects=[out / "SUMMARY.md"])
        self.add("p6-distance-A", 12, 1, self.script("distance.py", workspace, out / "distance", "a"), needs=own)
        # phase 7: the controls
        controls = [self.flow(f"p7-c1-{c}", 7, 1, {"configs": [], "levels": ["L1"], "half": [c],
                                                    "transfer_kinds": KINDS4}, needs=own) for c in REAL5]
        for name, pairs in (("c2", C2), ("c3", C3)):
            for source in dict.fromkeys(s for s, _ in pairs):
                controls.append(self.flow(f"p7-{name}-{source}", 7, 1, {
                    "configs": [], "levels": ["L1"], "transfer_kinds": KINDS4,
                    "controls": [[s, t, "L1"] for s, t in pairs if s == source]}, needs=own))
        g2 = self.add("p7-gate-G2", 7, 1, self.script("gates.py", workspace, out), needs=controls,
                      expects=[out / "GATES.yaml"])
        # phase 8: the nine pairs
        transfers = []
        for source in dict.fromkeys(s for s, _, _ in NINE):
            pairs = [[s, t, lv] for s, t, lv in NINE if s == source]
            transfers.append(self.flow(f"p8-transfers-{source}", 8, 1, {
                "configs": [], "transfer_kinds": KINDS4, "transfers": pairs, "concat": ["vgg19", "vit"],
                "warm": ["vgg19", "vit"]}, needs=[g2], needs_gate=["G2:view-ok|view-fails"]))
        self.add("p8-report-tier1", 14, 1, self.script("report_norris.py", workspace, out), needs=transfers,
                 expects=[out / "SUMMARY.md"])
        # phase 10: the derived datasets (tier 2, first)
        derived = []
        for c in EIGHT:
            for suffix in ("segmented", "exthidden") + (() if c in NO_EXTENDED else ("extended",)):
                name = f"{c}-{suffix}"
                derived.append(self.flow(f"p10-methods-{name}", 10, 2, {
                    "configs": [name], "levels": [main_level(c)], "encoders": ["vgg19", "vit"],
                    "r1": ["vgg19", "vit"], "b4": [name]}, needs=transfers, needs_gate=self.gd(name)))
        variants = {"seg->orig": ("segmented",), "seg->seg": ("segmented",), "exth->exth": ("exthidden",),
                    "ext->ext": ("extended",)}
        for variant, (technique,) in variants.items():
            for s, t, lv in NINE:
                if technique == "extended" and (s in NO_EXTENDED or t in NO_EXTENDED):
                    continue
                gates = self.gd(f"{s}-{technique}") + ([] if variant == "seg->orig" else self.gd(f"{t}-{technique}"))
                tag = variant.replace("->", "2")
                derived.append(self.flow(f"p10-{tag}-{s}-{t}", 10, 2, {
                    "configs": [], "transfer_kinds": ["vgg19", "vit"], "transfers": [[s, t, lv, variant]]},
                    needs=transfers, needs_gate=gates))
        self.add("p10-report", 14, 2, self.script("report_norris.py", workspace, out), needs=derived)
        # phase 9: the VAEs (tier 2, second)
        first = self.flow("p9-vae-first", 9, 2, {"configs": ["so101-side"], "levels": ["L1"], "seeds": [0],
                                                  "vae": ["so101-side"]}, needs=transfers)
        vaes = [self.flow(f"p9-vae-{c}", 9, 2, {"configs": [c], "vae": [c]}, needs=[first]) for c in VAE9]
        vaes.append(self.flow("p9-vae-nonrobot", 9, 2, {
            "configs": [], "levels": ["L1"], "nonrobot_vae": VT4, "bg_sources": BGSRC,
            "stl10_dir": str(DEMOPACKS / "_nonrobot" / "stl10")},
            needs=[first], needs_gate=self.gd(*[f"{c}-background" for c in BGSRC])))
        for target in VT4:
            vaes.append(self.flow(f"p9-vae-transfers-{target}", 9, 2, {
                "configs": [], "transfer_kinds": ["vae-gan", "vae-neo"],
                "transfers": [[s, target, "L1"] for s in EIGHT if s.split("-")[0] != target.split("-")[0]]},
                needs=vaes[:len(VAE9) + 1]))
        self.add("p9-report", 14, 2, self.script("report_norris.py", workspace, out), needs=vaes)
        # phase 11: the full matrix (tier 2, third)
        matrix = []
        for s in EIGHT:
            pairs = [[s, t, main_level(t)] for t in EIGHT if s.split("-")[0] != t.split("-")[0]]
            matrix.append(self.flow(f"p11-matrix-{s}", 11, 2, {
                "configs": [], "transfer_kinds": ["vgg19", "vit"], "transfers": pairs},
                needs=transfers, needs_gate=["G2:view-ok"]))
            matrix.append(self.flow(f"p11-matrix-vae-{s}", 11, 2, {
                "configs": [], "transfer_kinds": ["vae-gan"], "transfers": pairs},
                needs=vaes, needs_gate=["G2:view-ok"]))
        # phase 12: the distances (tier 2)
        self.add("p12-distance-B", 12, 2, self.script("distance.py", workspace, out / "distance", "a", "b"),
                 needs=matrix, needs_gate=["G2:view-ok"])
        self.add("p12-distance-C", 12, 2, self.script("distance.py", workspace, out / "distance", "c"),
                 needs=matrix, needs_gate=["G2:view-ok", "G1:holds"])
        self.add("p14-report", 14, 2, self.script("report_norris.py", workspace, out), needs=matrix,
                 expects=[out / "SUMMARY.md"])
        for unit in self.units:
            unit["expects"] = [str(e) for e in unit["expects"]]
            unit["command"] = [str(c) for c in unit["command"]]      # paths: units.yaml is safe_dump
        return self.units


# ---- 6.2 the ledger

def is_report(unit):
    """a report unit runs once each of its needs is final (done, skipped, or failed three times), on what exists"""
    return unit["name"].endswith("-report") or "-report-" in unit["name"]


class Ledger:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.events = [json.loads(line) for line in open(self.path)] if self.path.exists() else []

    def write(self, unit, event, **values):
        record = {"unit": unit, "event": event, "time": now(), **values}
        self.events.append(record)
        with open(self.path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        return record

    def current(self):
        """the events not superseded by a later "reset" of their unit (deviation 42)"""
        last_reset = {e["unit"]: i for i, e in enumerate(self.events) if e["event"] == "reset"}
        return [e for i, e in enumerate(self.events) if i > last_reset.get(e["unit"], -1)]

    def of(self, unit):
        return [e for e in self.current() if e["unit"] == unit]

    def state(self, unit):
        events = [e for e in self.of(unit) if e["event"] != "push-failed"]
        return events[-1]["event"] if events else None

    def failed_attempts(self, unit):
        return sum(e["event"] in ("failed", "partial") for e in self.of(unit))

    def attempts(self, unit):
        return sum(e["event"] == "started" for e in self.of(unit))


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


# ---- 6.4 stopping a process tree

def gpu_pids():
    try:
        text = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout
    except FileNotFoundError:
        return set()
    return {int(line.split(",")[0]) for line in text.splitlines() if line.strip()}


def stop_tree(pid, log=print, wait=30):
    """stops a process and all its descendants, the deepest first; returns the logged tree"""
    try:
        root = psutil.Process(pid)
        tree = root.children(recursive=True)
    except psutil.NoSuchProcess:
        return []
    logged = []
    for p in tree + [root]:
        try:
            logged.append((p.pid, " ".join(p.cmdline())))
        except psutil.Error:
            logged.append((p.pid, "?"))
    log(f"stopping the tree of {pid}: {logged}")
    for p in list(reversed(tree)) + [root]:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(tree + [root], timeout=wait)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=5)
    mine = {pid for pid, _ in logged}
    for left in gpu_pids() & mine:                # never a PID outside the logged tree
        try:
            psutil.Process(left).kill()
        except psutil.NoSuchProcess:
            pass
    return logged


# ---- the GPUs and the disk

def free_gpus():
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    free = [int(i) for i, used in (line.split(",") for line in text.splitlines() if line.strip())
            if int(used) < FREE_MIB]
    return free[:MAX_GPUS]


def free_disk_gb(path=FLOWS):
    return shutil.disk_usage(path).free / 1e9


# ---- the driver

class Driver:
    def __init__(self, work, out, paper=PAPER, git=True, settings=SETTINGS, units=None, report=True,
                 wait_gpu=600, pass_sleep=1800, waiting_limit=72 * 3600):
        self.work, self.out, self.paper = pathlib.Path(work), pathlib.Path(out), pathlib.Path(paper)
        self.git, self.report_after = git, report
        self.wait_gpu, self.pass_sleep, self.waiting_limit = wait_gpu, pass_sleep, waiting_limit
        for sub in ("logs", "pids"):
            (self.work / sub).mkdir(parents=True, exist_ok=True)
        self.freeze(settings)
        path = self.work / "units.yaml"
        if not path.exists():
            units = units if units is not None else Units(self.work, self.out, settings).make()
            for unit in units:
                unit.setdefault("stages", count_stages(unit, self.work, self.log))
            yaml.safe_dump(units, open(path, "w"), sort_keys=False)
        self.units = yaml.safe_load(open(path))
        self.ledger = Ledger(self.work / "ledger.jsonl")
        self.waiting_for_person = None
        self.push_failures = 0

    def freeze(self, settings):
        path = self.work / "SETTINGS.yaml"
        if not path.exists():
            yaml.safe_dump(settings, open(path, "w"), sort_keys=False)
        elif yaml.safe_load(open(path)) != json.loads(json.dumps(settings)):
            raise SystemExit(f"{path} differs from the driver's settings: a new workspace is a person's decision")

    def log(self, text):
        print(f"[{now()}] {text}", flush=True)

    # -- the gates

    def gate(self, gate):
        """True (satisfied), "waiting", or "skip" """
        kind, _, value = gate.partition(":")
        if kind == "GD":
            # value: <config>-<technique>; the approval may hold a line "EXCLUDED: <pack>, <pack>"
            approval = self.paper / "design" / "DATASETS-APPROVAL.md"
            checks = self.out / "datasets" / "checks.yaml"
            if not approval.exists() or not checks.exists():
                return "waiting"
            excluded = [line.split(":", 1)[1] for line in approval.read_text().splitlines()
                        if line.startswith("EXCLUDED:")]
            if any(value in [x.strip() for x in line.split(",")] for line in excluded):
                return "skip"
            status = {f"{config}-{technique}": state for config, techniques in (yaml.safe_load(open(checks)) or {}).items()
                      for technique, state in techniques.items()}.get(value)
            return "waiting" if status is None else True if status in ("pass", "mark") else "skip"
        gates = self.out / "GATES.yaml"
        outcome = (yaml.safe_load(open(gates)) or {}).get(kind, {}).get("outcome") if gates.exists() else None
        if outcome is None:
            return "skip"
        return True if outcome in value.split("|") else "skip"

    # -- one unit

    def budget(self, unit):
        if unit.get("budget_minutes"):
            return unit["budget_minutes"]
        times = []
        for other in self.units:
            if other["phase"] == unit["phase"] and other["kind"] == unit["kind"]:
                events = self.ledger.of(other["name"])
                done = [e for e in events if e["event"] == "done" and "minutes" in e]
                times += [e["minutes"] for e in done]
        if not times:
            return DEFAULT_BUDGET
        times.sort()
        return int(min(MAX_BUDGET, max(MIN_BUDGET, 3 * times[len(times) // 2])))

    def missing(self, unit, gpus):
        missing = [e for e in unit["expects"] if not pathlib.Path(e).exists()]
        if unit["kind"] == "flow":
            check = subprocess.run(unit["command"] + ["--check"], capture_output=True, text=True)
            if check.returncode != 0:
                missing.append("run_selfvp.py --check failed: " + check.stderr[-500:])
            missing += pending_stages(check.stdout)
        return missing

    def run(self, unit):
        name = unit["name"]
        attempt = self.ledger.attempts(name) + 1
        gpus = []
        if unit["kind"] == "flow":
            gpus, waited = free_gpus(), 0
            while not gpus:
                time.sleep(self.wait_gpu)
                waited += self.wait_gpu
                if waited % (6 * 3600) == 0:
                    self.progress(note=f"no free GPU for {waited // 3600} hours; still waiting")
                gpus = free_gpus()
        command = unit["command"] + (["--gpus", ",".join(map(str, gpus))] if gpus else [])
        log_path = self.work / "logs" / f"{name}.{attempt}.log"
        env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
        start = time.time()
        with open(log_path, "w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                       start_new_session=True)
        pid_path = self.work / "pids" / f"{name}.pid"
        pid_path.write_text(json.dumps({"pid": process.pid, "command": command}))
        self.ledger.write(name, "started", attempt=attempt, pid=process.pid, gpus=gpus)
        self.log(f"{name}: started (attempt {attempt}, pid {process.pid}, GPUs {gpus})")
        budget = self.budget(unit)
        try:
            status = process.wait(timeout=budget * 60)
        except subprocess.TimeoutExpired:
            stop_tree(process.pid, self.log)
            process.wait()
            status = f"timeout after {budget} minutes"
        minutes = round((time.time() - start) / 60, 2)
        pid_path.unlink(missing_ok=True)
        tail = log_path.read_text(errors="replace").splitlines()[-30:]
        if status == 0:
            missing = self.missing(unit, gpus)
            if not missing:
                return self.ledger.write(name, "done", attempt=attempt, minutes=minutes)
            return self.ledger.write(name, "partial", attempt=attempt, minutes=minutes, missing=missing[:50])
        return self.ledger.write(name, "failed", attempt=attempt, minutes=minutes, status=status, log=tail)

    def interrupted(self, unit):
        """rule 4: a unit started without a later event; stop what is left of it, count a failure"""
        pid_path = self.work / "pids" / f"{unit['name']}.pid"
        if pid_path.exists():
            recorded = json.loads(pid_path.read_text())
            try:
                process = psutil.Process(recorded["pid"])
                if process.cmdline()[:len(recorded["command"])] == recorded["command"]:
                    stop_tree(recorded["pid"], self.log)
            except psutil.NoSuchProcess:
                pass
            pid_path.unlink()
        self.ledger.write(unit["name"], "failed", attempt=self.ledger.attempts(unit["name"]),
                          status="interrupted: the driver stopped while the unit ran")

    # -- the loop

    def step(self, unit):
        """6.3 for one unit; returns the event written, or None"""
        name, state = unit["name"], self.ledger.state(unit["name"])
        if state in FINAL:
            return None
        if unit.get("requires_path") and not pathlib.Path(unit["requires_path"]).exists():
            return self.ledger.write(name, "skipped", reason=f"{unit['requires_path']} does not exist")
        for need in unit["needs"]:
            need_state = self.ledger.state(need)
            if is_report(unit):                # deviation 44: a report covers what was skipped (phase 14)
                if need_state not in FINAL and self.ledger.failed_attempts(need) < 3:
                    return None
                continue
            if need_state in ("skipped", "skipped-dependency") or self.ledger.failed_attempts(need) >= 3:
                return self.ledger.write(name, "skipped-dependency", dependency=need)
            if need_state != "done":
                return None                    # not yet: a later pass
        for gate in unit["needs_gate"]:
            result = self.gate(gate)
            if result == "waiting":
                return self.ledger.write(name, "waiting", gate=gate) if state != "waiting" else None
            if result == "skip":
                return self.ledger.write(name, "skipped", gate=gate)
        if state == "started":
            self.interrupted(unit)
        if self.ledger.failed_attempts(name) >= 3:
            return self.ledger.write(name, "skipped", reason="three failed attempts", after_failures=True)
        if free_disk_gb() < MIN_DISK_GB:
            self.stop(f"less than {MIN_DISK_GB} GB free on {FLOWS}")
        event = self.run(unit)
        if self.ledger.failed_attempts(name) >= 3 and event["event"] != "done":
            event = self.ledger.write(name, "skipped", reason="three failed attempts", after_failures=True)
        self.after(unit, event)
        return event

    def reset(self, names, reason):
        """gives the units in names a new start (their earlier events stay in the ledger, ignored), and with
        them every unit skipped for a dependency, which the next pass decides again"""
        for name in names:
            self.ledger.write(name, "reset", reason=reason)
        for unit in self.units:
            if self.ledger.state(unit["name"]) == "skipped-dependency":
                self.ledger.write(unit["name"], "reset", reason=f"a dependency was reset: {', '.join(names)}")

    def stop(self, reason):
        self.waiting_for_person = reason
        self.progress()
        self.commit("stopped")
        raise SystemExit(f"WAITING FOR A PERSON: {reason}")

    def check_stops(self):
        ran = [e for e in self.ledger.current() if e["event"] == "done" or e.get("after_failures")][-5:]
        if len(ran) == 5 and all(e.get("after_failures") for e in ran):
            errors = [self.ledger.of(e["unit"])[-2].get("log", [""])[-1:] for e in ran]
            self.stop(f"five units in a row skipped after three failed attempts; their last lines: {errors}")
        gates = self.out / "GATES.yaml"
        if gates.exists() and (yaml.safe_load(open(gates)) or {}).get("G2", {}).get("outcome") == "broken":
            self.stop("gate G2 is broken: the split halves do not reproduce the own encoder")

    def loop(self, once=False):
        waiting_since = None
        while True:
            progressed = False
            for unit in self.units:
                event = self.step(unit)
                if event is not None and event["event"] != "waiting":
                    progressed = True
                    self.check_stops()
            states = {u["name"]: self.ledger.state(u["name"]) for u in self.units}
            open_units = [n for n, s in states.items() if s not in FINAL]
            if not open_units:
                self.log("every unit is done or skipped")
                return
            if once:
                return
            if progressed:
                waiting_since = None
                continue
            waiting_since = waiting_since or time.time()
            if time.time() - waiting_since > self.waiting_limit:
                self.stop(f"only waiting units for {self.waiting_limit // 3600} hours: {open_units[:10]}")
            time.sleep(self.pass_sleep)

    # -- 6.5 after every unit

    def after(self, unit, event):
        if self.report_after and unit["phase"] >= 5 and not unit["name"].startswith(("p4-", "p3-")):
            subprocess.run([PYTHON, str(HERE / "report_norris.py"), str(FLOWS / WORKSPACE), str(self.out),
                            str(self.work / "ledger.jsonl")], capture_output=True)
        self.progress()
        self.commit(f"{unit['name']} {event['event']}")

    def commit(self, message):
        if not self.git:
            return
        out = self.out.relative_to(self.paper) if self.out.is_relative_to(self.paper) else None
        paths = ["design/PROGRESS-Norris.md"] + ([str(out)] if out and self.out.exists() else [])
        git = lambda *args: subprocess.run(["git", "-C", str(self.paper), *args], capture_output=True, text=True)  # noqa: E731
        git("add", *paths)
        git("commit", "-m", f"Norris run: {message}")
        plan = git("rev-parse", f"HEAD:{PLAN}").stdout.strip()
        if git("pull", "--rebase", "origin", "main").returncode != 0:
            git("rebase", "--abort")
        amended = plan != git("rev-parse", f"HEAD:{PLAN}").stdout.strip()
        if git("push", "origin", "main").returncode != 0:
            self.push_failures += 1
            self.ledger.write("-", "push-failed", count=self.push_failures)
            if self.push_failures >= 10:
                self.git = False
                self.stop("ten pushes in a row failed")
        else:
            self.push_failures = 0
        if amended:
            self.ledger.write("-", "plan-amended")
            self.stop(f"the pull brought a change of {PLAN}: do its amendments (section 0), then restart")

    # -- 6.6 PROGRESS-Norris.md

    def progress(self, note=None):
        path = self.paper / "design" / "PROGRESS-Norris.md"
        kept = keep_sections(path.read_text() if path.exists() else "")
        states = {u["name"]: self.ledger.state(u["name"]) for u in self.units}
        running = [e for e in self.ledger.current() if e["event"] == "started" and states.get(e["unit"]) == "started"]
        open_units = [u for u in self.units if states[u["name"]] not in FINAL]
        current = open_units[0] if open_units else None
        lines = ["# PROGRESS-Norris: the run of PLAN-Norris-2026-12-09", ""]
        if self.waiting_for_person:
            lines += [f"WAITING FOR A PERSON: {self.waiting_for_person}", ""]
        lines += ["## Now", "", f"- **Updated:** {now()} (by `norris_driver.py`)."]
        if current:
            lines.append(f"- **Tier {current['tier']}, phase {current['phase']}.**")
        lines += [f"- **Running:** `{e['unit']}` since {e['time']} (attempt {e['attempt']})." for e in running]
        if note:
            lines.append(f"- {note}")
        lines += ["", f"## {ESTIMATE}", ""] + estimate_section(self.units, self.ledger, len(free_gpus()))
        lines += ["", "## Gates", ""]
        gates = self.out / "GATES.yaml"
        values = yaml.safe_load(open(gates)) if gates.exists() else {}
        for gate in ("G1", "G2"):
            value = (values or {}).get(gate)
            lines.append(f"- **{gate}:** " + (f"{value['outcome']} ({json.dumps({k: v for k, v in value.items() if k != 'outcome'}, default=str)[:600]})"
                                              if value else "not reached"))
        counts = {}
        for state in states.values():
            counts[state or "left"] = counts.get(state or "left", 0) + 1
        lines += ["", "## Units", "", "| State | Units |", "|---|---|"]
        lines += [f"| {state} | {count} |" for state, count in sorted(counts.items())]
        lines += ["", "## Headlines", ""] + headlines(self.out / "SUMMARY.md")
        lines += ["", "## Failures and skipped units", ""]
        for u in self.units:
            state = states[u["name"]]
            if state in ("failed", "partial", "skipped", "skipped-dependency"):
                last = [e for e in self.ledger.of(u["name"]) if e["event"] in ("failed", "partial")][-1:]
                detail = (last[0].get("status") or last[0].get("missing", [""])[:3]) if last else ""
                reason = self.ledger.of(u["name"])[-1]
                why = reason.get("dependency") or reason.get("gate") or reason.get("reason") or ""
                lines.append(f"- `{u['name']}`: {state} {why} {detail}".rstrip())
        lines.append("")
        path.write_text("\n".join(lines) + "\n" + kept)


def keep_sections(text):
    """every '## ' section of the old file that the driver does not write, in its order"""
    parts = text.split("\n## ")
    kept = [p for p in parts[1:] if p.split("\n", 1)[0].strip() not in DRIVER_SECTIONS
            and not p.startswith(ESTIMATE)]          # the hand-written estimate is replaced (W11)
    return "".join("\n## " + p for p in kept).lstrip("\n") + ("\n" if kept else "")


# ---- W11 the estimate of the time

def pending_stages(stdout):
    """the stages that run_selfvp.py --check printed"""
    return [line[len(PENDING):] for line in stdout.splitlines() if line.startswith(PENDING)]


def count_stages(unit, work, log=print):
    """W11 step 1: a flow unit's unfinished stages (run_selfvp.py --check); a script unit is 1.
    The recipes_file of phases 6-14 does not exist yet: the count is made without it (the
    recipes change the names of the stages, not their number)."""
    if unit["kind"] != "flow":
        return 1
    params = yaml.safe_load(open(unit["command"][2]))
    params.pop("recipes_file", None)
    path = pathlib.Path(work) / "params" / f"{unit['name']}.count.yaml"
    yaml.safe_dump(params, open(path, "w"), sort_keys=False)
    check = subprocess.run(unit["command"][:2] + [str(path), "--check"], capture_output=True, text=True)
    path.unlink()
    if check.returncode != 0:
        log(f"{unit['name']}: run_selfvp.py --check failed, stages: 1: {check.stderr[-300:]}")
        return 1
    stages = len(pending_stages(check.stdout))
    log(f"{unit['name']}: {stages} stages")
    return max(1, stages)


def measured(ledger, name):
    """W11 step 3: (wall minutes, GPU minutes, GPUs) of every attempt of a unit"""
    wall = gpu = 0.0
    gpus = 1
    for e in ledger.of(name):
        if e["event"] == "started":
            gpus = max(1, len(e.get("gpus") or []))
        elif "minutes" in e:
            wall += e["minutes"]
            gpu += e["minutes"] * gpus
    return wall, gpu, gpus


def estimate(units, ledger, planned):
    """W11 step 4: one row per (tier, phase), in the order of the units"""
    groups = {}
    for u in units:
        groups.setdefault((u["tier"], u["phase"]), []).append(u)
    stages_of_phase = {}
    for u in units:
        stages_of_phase[u["phase"]] = stages_of_phase.get(u["phase"], 0) + u.get("stages", 1)
    state = {u["name"]: ledger.state(u["name"]) for u in units}
    finished = lambda u: state[u["name"]] in ("done", "partial")  # noqa: E731
    # the correction factor: the measured wall time of the finished phases over their plan
    phases = {}
    for u in units:
        phases.setdefault(u["phase"], []).append(u)
    real = plan = 0.0
    for phase, us in phases.items():
        if all(state[u["name"]] in FINAL for u in us) and not all(state[u["name"]] in CLOSED for u in us):
            real += sum(measured(ledger, u["name"])[0] for u in us) / 60
            plan += planned.get(phase, {}).get("wall_hours", 0)
    factor = real / plan if plan else 1.0
    rows = []
    for (tier, phase), us in groups.items():
        done = [u for u in us if finished(u)]
        open_units = [u for u in us if not finished(u) and state[u["name"]] not in CLOSED]
        times = [measured(ledger, u["name"]) for u in done]
        row = {"tier": tier, "phase": phase, "done": len([u for u in us if state[u["name"]] == "done"]),
               "all": len(us), "gpu_done": sum(t[1] for t in times) / 60, "wall_done": sum(t[0] for t in times) / 60,
               "waiting": any(state[u["name"]] == "waiting" for u in us)}
        left_stages = sum(u.get("stages", 1) for u in open_units)
        if all(state[u["name"]] in CLOSED for u in us):
            row.update(gpu_left=0.0, wall_left=0.0, basis="cancelled")
        elif not open_units:
            row.update(gpu_left=0.0, wall_left=0.0, basis="done")
        elif len([u for u in done if u.get("stages")]) >= 2:
            per_stage = row["wall_done"] / sum(u.get("stages", 1) for u in done)
            wall = left_stages * per_stage
            row.update(wall_left=wall, gpu_left=wall * sum(t[2] for t in times) / len(times), basis="measured")
        else:
            share = left_stages / stages_of_phase[phase]
            p = planned.get(phase, {})
            row.update(wall_left=p.get("wall_hours", 0) * share * factor,
                       gpu_left=p.get("gpu_hours", 0) * share * factor, basis=f"scaled ×{factor:.2f}")
        rows.append(row)
    return rows


def estimate_section(units, ledger, free, planned=None, start=None):
    """W11 step 5: the table, the tier totals and the projected ends"""
    planned = planned if planned is not None else (yaml.safe_load(open(ESTIMATES)) if ESTIMATES.exists() else {})
    source = planned.get("source", "") if planned else ""
    rows = estimate(units, ledger, {k: v for k, v in (planned or {}).items() if k != "source"})
    start = start or datetime.datetime.now()
    lines = [f"*Written by `norris_driver.py` at {start.isoformat(timespec='minutes')}; "
             f"the planned hours are those of `estimates.yaml` ({source or 'by hand'}).*", "",
             "| Phase | Units: done / all | GPU-hours: done | GPU-hours: left | Wall hours: left | Basis |",
             "|---|---|---|---|---|---|"]
    ends, at, waits = {}, start, []
    for tier in dict.fromkeys(r["tier"] for r in rows):
        tier_rows = [r for r in rows if r["tier"] == tier]
        for r in tier_rows:
            lines.append(f"| {r['phase']} | {r['done']} / {r['all']} | {r['gpu_done']:.1f} | {r['gpu_left']:.1f} | "
                         f"{r['wall_left']:.1f} | {r['basis']} |")
            # the projection: the GPUs free now stay free; a phase that waits for a person adds 24 hours
            hours = max(r["wall_left"], r["gpu_left"] / max(1, free)) if r["basis"] not in ("done", "cancelled") else 0
            if r["waiting"]:
                hours += 24
                waits.append(r["phase"])
            at += datetime.timedelta(hours=hours)
        lines.append(f"| **Tier {tier}** | {sum(r['done'] for r in tier_rows)} / {sum(r['all'] for r in tier_rows)} | "
                     f"{sum(r['gpu_done'] for r in tier_rows):.1f} | {sum(r['gpu_left'] for r in tier_rows):.1f} | "
                     f"{sum(r['wall_left'] for r in tier_rows):.1f} | |")
        ends[tier] = at
    current = next((r["tier"] for r in rows if r["basis"] not in ("done", "cancelled")), None)
    lines += ["", f"- **Free GPUs now:** {free}. The projection assumes they stay free."]
    if current is not None:
        lines.append(f"- **Projected end of tier {current}:** {ends[current].isoformat(timespec='minutes')}.")
    if 2 in ends:
        lines.append(f"- **Projected end of tier 2:** {ends[2].isoformat(timespec='minutes')}.")
    if waits:
        lines.append(f"- 24 hours are added for each phase that waits for a person: phases {waits}.")
    return lines


def headlines(summary):
    """the answers of SUMMARY.md"""
    if not summary.exists():
        return ["(none yet)"]
    text = summary.read_text()
    if "## The answers" not in text:
        return ["(none yet)"]
    return [line for line in text.split("## The answers", 1)[1].split("\n## ", 1)[0].splitlines() if line.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", default=str(PAPER / "build" / "norris"))
    parser.add_argument("--out", default=str(PAPER / "results" / "norris_02"))
    parser.add_argument("--no-git", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--reset", nargs="+", metavar="UNIT", help="retry these units (and the units skipped for "
                        "a dependency) at the next start, then exit")
    parser.add_argument("--reason", default="reset by hand")
    a = parser.parse_args()
    driver = Driver(a.work, a.out, git=not a.no_git)
    if a.reset:
        driver.reset(a.reset, a.reason)
    else:
        driver.loop(once=a.once)
