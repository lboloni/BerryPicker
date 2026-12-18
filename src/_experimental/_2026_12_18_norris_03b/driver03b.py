"""driver03b.py (PLAN-Norris-2026-12-18-CropSim, section 7): the driver of Norris_03b, the driver of Norris 03
(driver03.py) with the units of this plan. The new configurations train in the workspace Norris_03, beside the arms
they are compared with; the ledger, logs and progress are in build/norris_03b.

Tiers: 1 ur5-cropped, 2 franka-sim, 3 ur5-sim; each: own (vgg19, vit, R1), ft-b4, generic, then the same-robot
pairs of section 6 with the four kinds, then the checkpoint (checkpoint03b.py). The gate PACK:<config> of driver03
(the configuration in proprio_transfer_norris.yaml with L1, and its label check passed, here in
results/norris_03b/datasets/fk_check.csv).

usage: python driver03b.py [--no-git] [--once] [--dry-run] [--reset UNIT ...]"""
import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_2026_12_17_norris_03"))
import driver03 as d3  # noqa: E402

d3.WORK = d3.PAPER / "build" / "norris_03b"
d3.OUT = d3.PAPER / "results" / "norris_03b"
d3.PLAN = "design/PLAN-Norris-2026-12-18-CropSim.md"
d3.PROGRESS = "design/PROGRESS-Norris-2026-12-18-CropSim.md"
NEW = ["ur5-cropped", "franka-sim", "ur5-sim"]
d3.NEW7 = NEW                                     # the configurations behind the gate PACK:<config>
PARTNERS = {"ur5-cropped": ["ur5", "ur5-asu"], "franka-sim": ["panda", "franka-toto", "franka-taco"],
            "ur5-sim": ["ur5", "ur5-asu", "ur5-cropped"]}
d3.PLANNED = {"source": "PLAN-Norris-2026-12-18-CropSim section 7, from the ledger of Norris_03"}
d3.PLANNED.update({t: {"wall_hours": w, "gpu_hours": 4 * w} for t, w in {1: 1.8, 2: 2.0, 3: 2.2}.items()})


class UnitsB(d3.Units03):
    def checkpoint(self, tier, needs):
        return self.add(f"t{tier}-checkpoint-report", tier, tier,
                        [d3.PYTHON, str(HERE / "checkpoint03b.py"), str(tier)], needs=needs)

    def make(self):
        made = {}
        for tier, c in enumerate(NEW, 1):
            gate = [f"PACK:{c}"]
            own = self.flow(f"b-own-{c}", tier, {"configs": [c], "encoders": ["vgg19", "vit"], "r1": ["vgg19", "vit"]},
                            needs_gate=gate)
            ft = self.flow(f"b-ft-b4-{c}", tier, {"configs": [c], "encoders": d3.KINDS4, "b4": [c]}, needs_gate=gate)
            generic = self.flow(f"b-generic-{c}", tier, {"configs": [c], "generic": [c]}, needs_gate=gate)
            made[c] = [own, ft]
            units = [own, ft, generic]
            for p in PARTNERS[c]:
                pairs = [(c, p), (p, c)]
                units.append(self.pair_unit(f"b-pairs-{c}-{p}", tier, pairs, d3.KINDS4, [own, ft] + made.get(p, [])))
            self.checkpoint(tier, units)
        for unit in self.units:
            unit["expects"] = [str(e) for e in unit["expects"]]
            unit["command"] = [str(c) for c in unit["command"]]
        return self.units


class DriverB(d3.Driver03):
    def __init__(self, git=True):
        work = d3.WORK
        units = UnitsB(work, d3.OUT, d3.SETTINGS).make() if not (work / "units.yaml").exists() else None
        d3.Driver.__init__(self, work, d3.OUT, git=git, settings=d3.SETTINGS, units=units, report=False)

    def commit(self, message):
        super().commit(f"03b, {message}")

    def progress(self, note=None):
        super().progress(note)
        path = self.paper / d3.PROGRESS
        text = path.read_text().replace("# PROGRESS-Norris-2026-12-17: the run of PLAN-Norris-2026-12-17",
                                        "# PROGRESS-Norris-2026-12-18-CropSim: the run of PLAN-Norris-2026-12-18-CropSim")
        path.write_text(text.replace("results/norris_03/SUMMARY.md", "results/norris_03b/SUMMARY.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-git", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reset", nargs="+", metavar="UNIT")
    parser.add_argument("--reason", default="reset by hand")
    a = parser.parse_args()
    if a.dry_run:
        for u in UnitsB(d3.WORK / "dry", d3.OUT, d3.SETTINGS).make():
            print(u["tier"], u["name"], u["needs_gate"], "needs", len(u["needs"]))
        sys.exit()
    driver = DriverB(git=not a.no_git)
    if a.reset:
        driver.reset(a.reset, a.reason)
    else:
        driver.loop(once=a.once)
