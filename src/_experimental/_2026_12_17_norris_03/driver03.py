"""driver03.py (PLAN-Norris-2026-12-17, item 1.13): the driver of the run Norris_03. It uses the driver of
the run of 2026-12-09 (<prev>/norris_driver.py: the ledger, the units, the process trees, the GPUs) with:

- the units of the tiers 1-5 of section 6 (Units03.make); a tier ends with its checkpoint unit
  t<n>-checkpoint-report (checkpoint.py), which runs once every unit of the tier is final;
- the gate PACK:<config>: an OXE configuration waits until it is in proprio_transfer_norris.yaml
  with the level L1 and passed the label check (<out>/datasets/fk_check.csv); it is skipped when the
  check failed or the person left it out (design/DATASETS-APPROVAL.md, "oxe: approved except: ...");
- "the GPUs never wait": every pass runs the first unit that is ready, from the top of units.yaml;
- the file <work>/STOP: the driver ends after the running unit, with a partial checkpoint;
- the progress file design/PROGRESS-Norris-2026-12-17.md (section 10).

usage: python driver03.py [--no-git] [--once] [--reset UNIT ...]"""
import argparse
import csv
import pathlib
import subprocess
import sys
import time

import yaml

HERE = pathlib.Path(__file__).resolve().parent
PREV = HERE.parent / "_2026_12_10_norris_runs"
sys.path.insert(0, str(PREV))
import norris_driver as nd  # noqa: E402
from norris_driver import FINAL, PYTHON, Driver, Units, estimate_section, free_gpus, now  # noqa: E402

PAPER = nd.PAPER
WORKSPACE = "Norris_03"
WORK = PAPER / "build" / "norris_03"
OUT = PAPER / "results" / "norris_03"
PLAN = "design/PLAN-Norris-2026-12-17.md"
PROGRESS = "design/PROGRESS-Norris-2026-12-17.md"
CALIBRATION = PAPER / "results" / "norris_02" / "calibration.yaml"
DATASETS_YAML = HERE.parents[2] / "data" / "expruns" / "transfer_datasets" / "proprio_transfer_norris.yaml"

SIM2 = ["al5d-sim2-close", "al5d-sim2-wide"]
NEW6 = ["ur5-asu", "franka-toto", "franka-taco", "xarm7-ucsd", "cobotta-lsmo", "iiwa-stanford"]
NEW7 = ["ur5", "franka-toto", "franka-taco", "ur5-asu", "xarm7-ucsd", "iiwa-stanford", "cobotta-lsmo"]  # 7: order
OLDT = ["al5d-real", "so101-side", "koch-laptop", "panda"]
SAME = [("panda", "franka-toto"), ("franka-toto", "panda"), ("panda", "franka-taco"), ("franka-taco", "panda"),
        ("franka-toto", "franka-taco"), ("franka-taco", "franka-toto"), ("ur5", "ur5-asu"), ("ur5-asu", "ur5")]
CYCLE = ["ur5", "franka-toto", "xarm7-ucsd", "ur5-asu", "cobotta-lsmo", "franka-taco", "iiwa-stanford"]
KINDS4 = ["vgg19", "vit", "ft-vgg19", "ft-vit"]
VAE_TARGETS = ["so101-side", "koch-laptop", "panda"]

SETTINGS = {"workspace": WORKSPACE, "seeds": [0, 1, 2], "frame_step": 1, "k_shots": [20, 100, None],
            "regressors": ["mlp", "ridge", "knn"], "regressor_steps": 3000, "latent": 128, "epochs_sp": 10,
            "epochs_vae": 300, "datasets_run": "proprio_transfer_norris"}
# section 6: the planned wall hours of each tier with 4 GPUs (GPU-hours = 4 x wall)
PLANNED = {"source": "PLAN-Norris-2026-12-17 section 6, from the ledger of Norris_02"}
PLANNED.update({t: {"wall_hours": w, "gpu_hours": 4 * w} for t, w in {1: 4.1, 2: 3.5, 3: 2.6, 4: 5.6, 5: 6.0}.items()})
SECTIONS = ["Status", "The estimate", "Checkpoints", "Gates", "Units"]


def t1_sources(target):
    """section 5, T1: al5d-real, so101-side, panda; koch-laptop for panda into a Franka (that is C5)"""
    return ["al5d-real", "so101-side", "koch-laptop" if target.startswith("franka") else "panda"]


def is_control(source, target):
    """the flow's rule 1: one robot when the first word is the same (franka-toto, franka-taco; ur5, ur5-asu);
    panda <-> franka-* of C5 are therefore run as transfers and marked C5 by the analysis"""
    return source.split("-")[0] == target.split("-")[0]


def pairs_of_tier3():
    """the 62 ordered pairs of tier 3, in the order C5, T2, T1, T3"""
    t2 = [(s, t) for s in NEW7 for t in OLDT if (s, t) not in SAME]
    t1 = [(s, t) for t in NEW7 for s in t1_sources(t)]
    t3 = [(CYCLE[i], CYCLE[(i + 1) % len(CYCLE)]) for i in range(len(CYCLE))]
    return {"C5": list(SAME), "T2": t2, "T1": t1, "T3": t3}


class Units03(Units):
    def flow(self, name, tier, params, needs=(), needs_gate=(), budget=None):
        p = {"flow_name": self.s["workspace"], "datasets_run": self.s["datasets_run"], "seeds": self.s["seeds"],
             "k_shots": self.s["k_shots"], "frame_step": self.s["frame_step"], "epochs_sp": self.s["epochs_sp"],
             "epochs_vae": self.s["epochs_vae"], "regressors": self.s["regressors"],
             "regressor_steps": self.s["regressor_steps"], "selection": True, "recipes_file": str(CALIBRATION),
             "levels": ["L1"]}
        p.update(params)
        path = self.work / "params" / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        yaml.safe_dump(p, open(path, "w"), sort_keys=False)
        return self.add(name, tier, tier, [PYTHON, str(PREV / "run_selfvp.py"), str(path)], "flow", needs,
                        needs_gate, budget=budget)

    def checkpoint(self, tier, needs):
        return self.add(f"t{tier}-checkpoint-report", tier, tier,
                        [PYTHON, str(HERE / "checkpoint.py"), str(tier)], needs=needs)

    def pair_unit(self, name, tier, pairs, kinds, needs):
        controls = [[s, t, "L1"] for s, t in pairs if is_control(s, t)]
        transfers = [[s, t, "L1"] for s, t in pairs if not is_control(s, t)]
        gates = [f"PACK:{c}" for c in dict.fromkeys(c for pair in pairs for c in pair)]
        return self.flow(name, tier, {"configs": [], "transfer_kinds": kinds, "controls": controls,
                                      "transfers": transfers}, needs=needs, needs_gate=gates)

    def make(self):
        copy = self.add("t0-copy-encoders", 1, 1, [PYTHON, str(HERE / "copy_encoders.py")])
        # tier 1: SIM2, as al5d-oct-sim in Norris_02, at L1
        tier = []
        for c in SIM2:
            tier.append(self.flow(f"s2-own-{c}", 1, {"configs": [c], "encoders": ["vgg19", "vit"],
                                                     "r1": ["vgg19", "vit"]}))
            tier.append(self.flow(f"s2-ft-b4-{c}", 1, {"configs": [c], "encoders": KINDS4, "b4": [c]}))
            tier.append(self.flow(f"s2-generic-{c}", 1, {"configs": [c], "generic": [c]}))
            tier.append(self.flow(f"s2-c3-{c}", 1, {"configs": [], "transfer_kinds": KINDS4, "controls": [
                [c, "al5d-real", "L1"], ["al5d-real", c, "L1"]]}, needs=tier[-3:-1] + [copy]))
            tier.append(self.flow(f"s2-transfers-{c}", 1, {"configs": [], "transfer_kinds": KINDS4, "transfers": [
                [c, "so101-side", "L1"]]}, needs=tier[-4:-2]))
        c1 = self.checkpoint(1, [copy] + tier)
        # tier 2: the methods on NEW7 (frozen kinds and R1)
        own = {c: self.flow(f"x4-own-{c}", 2, {"configs": [c], "encoders": ["vgg19", "vit"], "r1": ["vgg19", "vit"]},
                            needs_gate=[f"PACK:{c}"]) for c in NEW7}
        c2 = self.checkpoint(2, list(own.values()))
        # tier 3: T-F1 on C5, T2, T1, T3
        sets, tier3 = pairs_of_tier3(), []
        need = lambda pair: [own[c] if c in own else copy for c in pair]  # noqa: E731
        for s, t in sets["C5"]:
            tier3.append(self.pair_unit(f"x5-c5-{s}-{t}", 3, [(s, t)], ["vgg19", "vit"], need((s, t))))
        for s in NEW7:
            pairs = [p for p in sets["T2"] if p[0] == s]
            tier3.append(self.pair_unit(f"x6-t2-{s}", 3, pairs, ["vgg19", "vit"], [own[s]]))
        for t in NEW7:
            pairs = [p for p in sets["T1"] if p[1] == t]
            tier3.append(self.pair_unit(f"x6-t1-{t}", 3, pairs, ["vgg19", "vit"], [copy, own[t]]))
        for s, t in sets["T3"]:
            tier3.append(self.pair_unit(f"x6-t3-{s}-{t}", 3, [(s, t)], ["vgg19", "vit"], [own[s], own[t]]))
        c3 = self.checkpoint(3, tier3)
        # tier 4: the fine-tuned kinds on NEW7, T-FT1 on C5, the own encoder
        ft = {c: self.flow(f"x4-ft-{c}", 4, {"configs": [c], "encoders": ["ft-vgg19", "ft-vit"]},
                           needs=[own[c]], needs_gate=[f"PACK:{c}"]) for c in NEW7}
        tier4 = list(ft.values())
        for s, t in SAME:
            tier4.append(self.pair_unit(f"x5-c5ft-{s}-{t}", 4, [(s, t)], ["ft-vgg19", "ft-vit"],
                                        [ft[c] if c in ft else copy for c in (s, t)]))
        tier4.append(self.add("x4-choose-own", 4, 4, self.script("choose_own.py", nd.FLOWS / WORKSPACE, self.out),
                              needs=list(ft.values()), expects=[self.out / "own_encoder.yaml"]))
        c4 = self.checkpoint(4, tier4)
        # tier 5: the VAEs of SIM2 and their transfers
        tier5 = []
        for c in SIM2:
            vae = self.flow(f"s2-vae-{c}", 5, {"configs": [c], "vae": [c]}, budget=720)
            tier5 += [vae, self.flow(f"s2-vae-transfers-{c}", 5, {
                "configs": [], "transfer_kinds": ["vae-gan", "vae-neo"],
                "transfers": [[c, t, "L1"] for t in VAE_TARGETS]}, needs=[vae])]
        self.checkpoint(5, tier5)
        del c1, c2, c3, c4
        for unit in self.units:
            unit["expects"] = [str(e) for e in unit["expects"]]
            unit["command"] = [str(c) for c in unit["command"]]
        return self.units

    def script(self, script, *args):
        return [PYTHON, str(PREV / script), *map(str, args)]


def fk_status(out, config):
    """True (passed), False (failed) or None (not checked yet), from <out>/datasets/fk_check.csv"""
    path = pathlib.Path(out) / "datasets" / "fk_check.csv"
    if not path.exists():
        return None
    rows = [r for r in csv.DictReader(open(path)) if r["configuration"] == config]
    return None if not rows else rows[-1]["passes"].strip().lower() == "true"


_count_stages = nd.count_stages


def count_known(unit, work, log=print):
    """the stages of a unit (W11); 1 for a unit with a configuration that is not imported yet, whose
    --check would fail; the driver of 2026-12-09 counts every unit when it writes units.yaml"""
    if unit["kind"] == "flow":
        p = yaml.safe_load(open(unit["command"][2]))
        names = set(p.get("configs") or []) | {c for e in p.get("transfers", []) + p.get("controls", []) for c in e[:2]}
        known = yaml.safe_load(open(DATASETS_YAML))["configs"]
        if any(n not in known or "L1" not in known[n]["levels"] for n in names):
            return 1
    return _count_stages(unit, work, log)


nd.count_stages = count_known


class Driver03(Driver):
    def __init__(self, work=WORK, out=OUT, git=True):
        super().__init__(work, out, git=git, settings=SETTINGS, units=Units03(work, out, SETTINGS).make()
                         if not (pathlib.Path(work) / "units.yaml").exists() else None, report=False)

    # -- the gates

    def gate(self, gate):
        kind, _, config = gate.partition(":")
        if kind != "PACK":
            return super().gate(gate)
        if config not in NEW7:
            return True
        approval = self.paper / "design" / "DATASETS-APPROVAL.md"
        for line in (approval.read_text().splitlines() if approval.exists() else []):
            if line.startswith("oxe: approved except:") and config in [c.strip() for c in line.split(":", 2)[2].split(",")]:
                return "skip"
        configs = yaml.safe_load(open(DATASETS_YAML))["configs"]
        if config not in configs or "L1" not in configs[config]["levels"]:
            return "waiting"
        status = fk_status(self.out, config)
        return "waiting" if status is None else True if status else "skip"

    # -- the loop: the first ready unit from the top, every pass

    def loop(self, once=False):
        waiting_since = None
        while True:
            if (self.work / "STOP").exists():
                self.log("STOP file: partial checkpoint, then exit")
                subprocess.run([PYTHON, str(HERE / "checkpoint.py"), "partial"])
                self.progress(note="stopped by the STOP file")
                self.commit("stopped by the STOP file")
                return
            self.ledger = nd.Ledger(self.work / "ledger.jsonl")   # a --reset from outside counts at once
            event = None
            for unit in self.units:
                event = self.step(unit)
                if event is not None and event["event"] != "waiting":
                    self.check_stops()
                    break
                event = None
            states = {u["name"]: self.ledger.state(u["name"]) for u in self.units}
            open_units = [n for n, s in states.items() if s not in FINAL]
            if not open_units:
                self.log("every unit is done or skipped")
                self.progress()
                self.commit("every unit is done or skipped")
                return
            if once:
                return
            if event is not None:
                waiting_since = None
                continue
            waiting_since = waiting_since or time.time()
            if time.time() - waiting_since > self.waiting_limit:
                self.stop(f"only waiting units for {self.waiting_limit // 3600} hours: {open_units[:10]}")
            self.progress(note=f"waiting: {', '.join(open_units[:5])}")
            time.sleep(min(self.pass_sleep, 600))

    # -- after every unit, the commit

    def after(self, unit, event):
        self.progress()
        self.commit(f"{unit['name']} {event['event']}")

    def commit(self, message):
        if not self.git:
            return
        paths = [PROGRESS] + ([str(self.out.relative_to(self.paper))] if self.out.exists() else [])
        git = lambda *args: subprocess.run(["git", "-C", str(self.paper), *args], capture_output=True, text=True)  # noqa: E731
        git("add", *paths)
        git("commit", "-m", f"Norris 03: {message}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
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

    # -- section 10, the progress file

    def progress(self, note=None):
        path = self.paper / PROGRESS
        old = path.read_text() if path.exists() else ""
        kept = "".join("\n## " + p for p in old.split("\n## ")[1:] if p.split("\n", 1)[0].strip() not in SECTIONS)
        states = {u["name"]: self.ledger.state(u["name"]) for u in self.units}
        running = [e for e in self.ledger.current() if e["event"] == "started" and states.get(e["unit"]) == "started"]
        first = [e["time"] for e in self.ledger.events if e["event"] == "started"][:1]
        lines = ["# PROGRESS-Norris-2026-12-17: the run of PLAN-Norris-2026-12-17", ""]
        if self.waiting_for_person:
            lines += [f"WAITING FOR A PERSON: {self.waiting_for_person}", ""]
        for line in old.splitlines():
            if line.startswith("WAITING FOR A PERSON:") and line[len("WAITING FOR A PERSON: "):] != self.waiting_for_person:
                lines += [line, ""]
        lines += ["## Status", "", f"- **Updated:** {now()} (by `driver03.py`)."]
        if first:
            lines.append(f"- **Started:** {first[0]}.")
        lines += [f"- **Running:** `{e['unit']}` (tier {next(u['tier'] for u in self.units if u['name'] == e['unit'])}) "
                  f"since {e['time']}, GPUs {e.get('gpus')}." for e in running]
        if note:
            lines.append(f"- {note}")
        lines += ["", "## The estimate", "", "*The rows are the tiers (the column \"Phase\" is the tier).*", ""]
        lines += estimate_section(self.units, self.ledger, len(free_gpus()), planned=PLANNED)
        lines += ["", "## Checkpoints", ""]
        for tier in range(1, 6):
            us = [u for u in self.units if u["tier"] == tier and not u["name"].endswith("-report")]
            done = sum(states[u["name"]] == "done" for u in us)
            cp = states.get(f"t{tier}-checkpoint-report")
            word = "COMPLETE" if cp == "done" else "not reached"
            lines.append(f"- **Tier {tier}:** {word}; units {done} / {len(us)} done. See `results/norris_03/SUMMARY.md`.")
        lines += ["", "## Gates", ""]
        for c in NEW7:
            lines.append(f"- **GL `{c}`:** {self.gate('PACK:' + c)}")
        counts = {}
        for s in states.values():
            counts[s or "left"] = counts.get(s or "left", 0) + 1
        lines += ["", "## Units", "", "| Unit | Tier | State |", "|---|---|---|"]
        lines += [f"| `{u['name']}` | {u['tier']} | {states[u['name']] or 'left'} |" for u in self.units]
        lines += ["", "| State | Count |", "|---|---|"] + [f"| {s} | {n} |" for s, n in sorted(counts.items())]
        path.write_text("\n".join(lines) + "\n" + kept)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-git", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the units and their tiers, then exit")
    parser.add_argument("--reset", nargs="+", metavar="UNIT")
    parser.add_argument("--reason", default="reset by hand")
    a = parser.parse_args()
    if a.dry_run:
        units = Units03(WORK / "dry", OUT, SETTINGS).make()
        for u in units:
            print(u["tier"], u["name"], u["needs_gate"], "needs", len(u["needs"]))
        print(len(units), "units;", sum(len(v) for v in pairs_of_tier3().values()), "pairs in tier 3")
        sys.exit()
    driver = Driver03(git=not a.no_git)
    if a.reset:
        driver.reset(a.reset, a.reason)
    else:
        driver.loop(once=a.once)
