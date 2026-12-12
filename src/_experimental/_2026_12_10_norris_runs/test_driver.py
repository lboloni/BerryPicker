"""Tests of norris_driver.py (PLAN-Norris-2026-12-09, W10): the driver checks of the smoke phase
(section 7) with fake units whose commands are sleep, false and touch, and the units of the
phases built through SelfVPFlow.

Run from the BerryPicker root:
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 <venv>/bin/python -m pytest src/_experimental/_2026_12_10_norris_runs
"""
import json
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest

import psutil
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import norris_driver as nd  # noqa: E402


def unit(name, command, needs=(), expects=(), budget=None, gate=()):
    return {"name": name, "phase": 3, "tier": 1, "kind": "script", "command": command, "needs": list(needs),
            "needs_gate": list(gate), "expects": [str(e) for e in expects], "budget_minutes": budget,
            "requires_path": None}


class DriverCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        (self.root / "paper" / "design").mkdir(parents=True)
        (self.root / "paper" / "design" / "PROGRESS-Norris.md").write_text(
            "# PROGRESS\n\n## Now\n\nold\n\n## Deviations, by the agent\n\n1. kept\n\n## Environment (phase 0)\n\nkept too\n")
        self.out = self.root / "paper" / "results" / "norris_02"

    def tearDown(self):
        self.tmp.cleanup()

    def driver(self, units, **kw):
        return nd.Driver(self.root / "work", self.out, paper=self.root / "paper", git=False, units=units,
                         report=False, pass_sleep=0, **kw)


class TestLoop(DriverCase):
    def test_failing_unit_is_skipped_and_the_next_runs(self):
        flag = self.root / "ran"
        d = self.driver([unit("fails", ["false"]), unit("after", ["touch", str(flag)], expects=[flag]),
                         unit("dependent", ["true"], needs=["fails"])])
        d.loop()
        states = {u: d.ledger.state(u) for u in ("fails", "after", "dependent")}
        self.assertEqual(states, {"fails": "skipped", "after": "done", "dependent": "skipped-dependency"})
        self.assertEqual(d.ledger.attempts("fails"), 3)
        self.assertEqual(d.ledger.attempts("after"), 1)

    def test_hanging_unit_is_stopped_with_its_tree(self):
        start = time.time()
        d = self.driver([unit("hangs", ["bash", "-c", "sleep 100000 & sleep 100000"], budget=0.03)])
        d.step(d.units[0])
        event = d.ledger.of("hangs")[-1]
        self.assertEqual(event["event"], "failed")
        self.assertIn("timeout", event["status"])
        time.sleep(0.5)
        left = [p for p in psutil.process_iter(["cmdline", "create_time", "status"])
                if p.info["cmdline"] == ["sleep", "100000"] and p.info["create_time"] >= start - 1
                and p.info["status"] != psutil.STATUS_ZOMBIE]
        self.assertEqual(left, [])

    def test_crash_counts_one_attempt_and_stops_the_old_tree(self):
        flag = self.root / "second"
        units = [unit("first", ["true"]), unit("second", ["touch", str(flag)], expects=[flag])]
        d = self.driver(units)
        d.step(d.units[0])
        old = subprocess.Popen(["sleep", "100000"], start_new_session=True)   # the second unit, still running
        d.ledger.write("second", "started", attempt=1, pid=old.pid)
        (d.work / "pids" / "second.pid").write_text(json.dumps({"pid": old.pid, "command": ["sleep", "100000"]}))
        again = self.driver(None)                                    # a new driver: units.yaml exists
        again.loop()
        old.wait(timeout=10)
        self.assertEqual([e["event"] for e in again.ledger.of("first")], ["started", "done"])
        self.assertEqual([e["event"] for e in again.ledger.of("second")], ["started", "failed", "started", "done"])

    def test_partial_unit_is_retried(self):
        a, b = self.root / "a", self.root / "b"
        d = self.driver([unit("partial", ["bash", "-c", f"test -e {a} && touch {b}; touch {a}"], expects=[a, b])])
        d.step(d.units[0])
        self.assertEqual(d.ledger.state("partial"), "partial")
        self.assertEqual(d.ledger.of("partial")[-1]["missing"], [str(b)])
        d.step(d.units[0])
        self.assertEqual(d.ledger.state("partial"), "done")

    def test_gates(self):
        self.out.mkdir(parents=True)
        d = self.driver([unit("ds", ["true"], gate=["GD:so101-side-segmented"]),
                         unit("g1", ["true"], gate=["G1:holds"]), unit("g2", ["true"], gate=["G2:view-ok|view-fails"])])
        yaml.safe_dump({"G1": {"outcome": "fails"}, "G2": {"outcome": "view-fails"}}, open(self.out / "GATES.yaml", "w"))
        d.loop(once=True)
        self.assertEqual([d.ledger.state(u) for u in ("ds", "g1", "g2")], ["waiting", "skipped", "done"])
        (self.out / "datasets").mkdir()
        yaml.safe_dump({"so101-side": {"segmented": "mark"}}, open(self.out / "datasets" / "checks.yaml", "w"))
        (self.root / "paper" / "design" / "DATASETS-APPROVAL.md").write_text("approved\nEXCLUDED: ur5-extended\n")
        self.assertIs(d.gate("GD:so101-side-segmented"), True)
        self.assertEqual(d.gate("GD:ur5-extended"), "skip")
        self.assertEqual(d.gate("GD:g1-segmented"), "waiting")
        d.loop(once=True)
        self.assertEqual(d.ledger.state("ds"), "done")

    def test_settings_are_frozen(self):
        self.driver([])
        with self.assertRaises(SystemExit):
            nd.Driver(self.root / "work", self.out, paper=self.root / "paper", git=False, units=[],
                      settings=dict(nd.SETTINGS, seeds=[0]))

    def test_reset_retries_a_skipped_unit_and_its_dependents(self):
        flag = self.root / "fixed"
        units = [unit("flaky", ["test", "-e", str(flag)]), unit("dependent", ["true"], needs=["flaky"])]
        d = self.driver(units)
        d.loop()
        self.assertEqual(d.ledger.state("dependent"), "skipped-dependency")
        flag.touch()
        d.reset(["flaky"], "fixed by hand")
        d = self.driver(units)                 # a new start reads the ledger again
        self.assertEqual(d.ledger.state("flaky"), None)
        self.assertEqual(d.ledger.state("dependent"), None)
        d.loop()
        self.assertEqual({u: d.ledger.state(u) for u in ("flaky", "dependent")}, {"flaky": "done", "dependent": "done"})
        self.assertEqual(d.ledger.attempts("flaky"), 1)
        self.assertEqual(sum(e["unit"] == "flaky" and e["event"] == "failed" for e in d.ledger.events), 3)

    def test_a_report_runs_after_a_skipped_dependency(self):
        """deviation 44: a report runs on what exists, after its needs are done or skipped"""
        flag = self.root / "reported"
        d = self.driver([unit("fails", ["false"]), unit("works", ["true"]),
                         unit("p1-report", ["touch", str(flag)], needs=["fails", "works"], expects=[flag]),
                         unit("dependent", ["true"], needs=["fails"])])
        d.loop()
        self.assertEqual(d.ledger.state("p1-report"), "done")
        self.assertEqual(d.ledger.state("dependent"), "skipped-dependency")

    def test_five_skipped_units_stop_the_driver(self):
        d = self.driver([unit(f"f{i}", ["false"]) for i in range(6)])
        with self.assertRaises(SystemExit):
            d.loop()
        self.assertEqual(d.ledger.failed_attempts("f5"), 2)          # retried pass by pass, never skipped
        self.assertNotEqual(d.ledger.state("f5"), "skipped")
        self.assertIn("WAITING FOR A PERSON", (self.root / "paper" / "design" / "PROGRESS-Norris.md").read_text())

    def test_progress_keeps_the_agent_sections(self):
        d = self.driver([unit("one", ["true"]), unit("two", ["false"])])
        d.step(d.units[0])
        text = (self.root / "paper" / "design" / "PROGRESS-Norris.md").read_text()
        self.assertIn("1. kept", text)
        self.assertIn("kept too", text)
        self.assertNotIn("old", text)
        self.assertLess(text.index("## Units"), text.index("## Deviations, by the agent"))
        self.assertIn("| done | 1 |", text)


class TestCommit(DriverCase):
    def test_commit_and_push(self):
        remote, paper = self.root / "remote.git", self.root / "paper"
        git = lambda *a, cwd=paper: subprocess.run(["git", *a], cwd=cwd, capture_output=True, check=True)  # noqa: E731
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
        subprocess.run(["git", "symbolic-ref", "HEAD", "refs/heads/main"], cwd=remote, check=True)
        git("init", "-q")
        git("checkout", "-q", "-b", "main")
        git("config", "user.email", "t@t")
        git("config", "user.name", "t")
        git("remote", "add", "origin", str(remote))
        git("add", ".")
        git("commit", "-qm", "start")
        git("push", "-q", "origin", "main")
        d = self.driver([unit("one", ["true"])])
        d.git = True
        d.loop()
        log = subprocess.run(["git", "log", "--oneline", "main"], cwd=remote, capture_output=True, text=True).stdout
        self.assertIn("Norris run: one done", log)
        self.assertEqual(d.push_failures, 0)


class TestPlanAmended(DriverCase):
    def test_a_pulled_change_of_the_plan_stops_after_the_push(self):
        remote, paper, other = self.root / "remote.git", self.root / "paper", self.root / "other"
        git = lambda *a, cwd=paper: subprocess.run(["git", *a], cwd=cwd, capture_output=True, check=True)  # noqa: E731
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
        subprocess.run(["git", "symbolic-ref", "HEAD", "refs/heads/main"], cwd=remote, check=True)
        (paper / nd.PLAN).write_text("plan\n")
        git("init", "-q")
        git("checkout", "-q", "-b", "main")
        git("config", "user.email", "t@t")
        git("config", "user.name", "t")
        git("remote", "add", "origin", str(remote))
        git("add", ".")
        git("commit", "-qm", "start")
        git("push", "-q", "origin", "main")
        subprocess.run(["git", "clone", "-q", str(remote), str(other)], check=True)
        git("config", "user.email", "t@t", cwd=other)
        git("config", "user.name", "t", cwd=other)
        (other / nd.PLAN).write_text("plan\n\n## 0. Amendments\n")
        git("commit", "-qam", "amendment", cwd=other)
        git("push", "-q", "origin", "main", cwd=other)
        d = self.driver([unit("one", ["true"]), unit("two", ["true"])])
        d.git = True
        with self.assertRaises(SystemExit) as stop:
            d.loop()
        self.assertIn("PLAN-Norris", str(stop.exception))
        self.assertEqual(d.ledger.state("one"), "done")
        self.assertIsNone(d.ledger.state("two"))                     # nothing runs after the amendment
        log = subprocess.run(["git", "log", "--oneline", "main"], cwd=remote, capture_output=True, text=True).stdout
        self.assertIn("Norris run: one done", log)
        self.assertIn("WAITING FOR A PERSON", (paper / "design" / "PROGRESS-Norris.md").read_text())


class TestEstimate(unittest.TestCase):
    """W11, step 6: the estimate of the time on a synthetic ledger and units.yaml"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = nd.Ledger(pathlib.Path(self.tmp.name, "ledger.jsonl"))

    def tearDown(self):
        self.tmp.cleanup()

    def finish(self, name, minutes, gpus=(0,)):
        self.ledger.write(name, "started", attempt=1, gpus=list(gpus))
        self.ledger.write(name, "done", attempt=1, minutes=minutes)

    def units(self, phase, n, stages=10, tier=1):
        return [dict(unit(f"p{phase}-{i}", ["true"]), phase=phase, tier=tier, stages=stages) for i in range(n)]

    def row(self, rows, phase):
        return next(r for r in rows if r["phase"] == phase)

    def test_measured(self):
        units = self.units(6, 5)
        for u in units[:2]:
            self.finish(u["name"], 20)
        r = self.row(nd.estimate(units, self.ledger, {6: {"gpu_hours": 70, "wall_hours": 18}}), 6)
        self.assertEqual(r["basis"], "measured")
        self.assertAlmostEqual(r["wall_left"], 1.0)
        self.assertAlmostEqual(r["gpu_done"], 40 / 60)

    def test_scaled(self):
        units = self.units(5, 1, stages=1) + self.units(6, 3)
        self.finish(units[0]["name"], 90)                            # planned 1 hour, took 1.5
        rows = nd.estimate(units, self.ledger, {5: {"gpu_hours": 1, "wall_hours": 1},
                                                6: {"gpu_hours": 20, "wall_hours": 10}})
        self.assertEqual(self.row(rows, 5)["basis"], "done")
        r = self.row(rows, 6)
        self.assertEqual(r["basis"], "scaled ×1.50")
        self.assertAlmostEqual(r["wall_left"], 15.0)
        self.assertAlmostEqual(r["gpu_left"], 30.0)

    def test_cancelled(self):
        units = self.units(11, 2, tier=2)
        for u in units:
            self.ledger.write(u["name"], "skipped", gate="G2:view-ok")
        r = self.row(nd.estimate(units, self.ledger, {11: {"gpu_hours": 40, "wall_hours": 10}}), 11)
        self.assertEqual((r["basis"], r["wall_left"], r["gpu_left"]), ("cancelled", 0.0, 0.0))

    def test_section_is_second_and_replaces_the_hand_written_one(self):
        root = pathlib.Path(self.tmp.name)
        (root / "paper" / "design").mkdir(parents=True)
        path = root / "paper" / "design" / "PROGRESS-Norris.md"
        path.write_text("# PROGRESS\n\n## The estimate of the time (by hand, 2026-12-09, before phase 2)\n\nhand table\n\n"
                        "## Now\n\nold\n\n## Deviations, by the agent\n\n1. kept\n")
        d = nd.Driver(root / "work", root / "out", paper=root / "paper", git=False, units=self.units(3, 2),
                      report=False, pass_sleep=0)
        d.progress()
        text = path.read_text()
        sections = [line for line in text.splitlines() if line.startswith("## ")]
        self.assertEqual(sections[:2], ["## Now", "## The estimate of the time"])
        self.assertNotIn("hand table", text)
        self.assertIn("1. kept", text)
        self.assertIn("| 3 | 0 / 2 |", text)

    def test_projection_adds_a_day_for_a_waiting_phase(self):
        units = self.units(10, 2, tier=2)
        self.ledger.write(units[0]["name"], "waiting", gate="GD:x")
        start = nd.datetime.datetime(2026, 12, 10, 0, 0)
        lines = nd.estimate_section(units, self.ledger, 4, {10: {"gpu_hours": 4, "wall_hours": 2}}, start=start)
        self.assertIn("- **Projected end of tier 2:** 2026-12-11T02:00.", lines)

    def test_pending_stages(self):
        out = "***ExpRun**: Loading pointer config file:\n\t/home/x.yaml\npending: Train_a\npending: selfvp_b\n"
        self.assertEqual(nd.pending_stages(out), ["Train_a", "selfvp_b"])


class TestUnits(unittest.TestCase):
    """The units of the phases: unique names, existing needs, and every flow unit builds in SelfVPFlow"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = pathlib.Path(cls.tmp.name, "out")
        cls.units = nd.Units(pathlib.Path(cls.tmp.name, "work"), cls.out, nd.SETTINGS).make()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_units_yaml_can_be_written(self):
        yaml.safe_dump(self.units)

    def test_names_and_needs(self):
        names = [u["name"] for u in self.units]
        self.assertEqual(len(names), len(set(names)))
        for i, u in enumerate(self.units):
            self.assertTrue(set(u["needs"]) <= set(names[:i]), u["name"])
        phases = {u["name"].split("-")[0] for u in self.units}
        self.assertEqual(phases, {"p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p14"})
        self.assertEqual(len([u for u in self.units if u["name"].startswith("p4-build-")]), 32)

    def test_flow_units_build(self):
        sys.path.insert(0, str(HERE.parents[1]))
        from demonstration.demopack import group_chooser_sp_vp_standard
        from exp_run_config import Config
        from flow import setup_flow
        from selfvp_flow import FAMILIES, SelfVPFlow
        saved = Config().get_exprun_path(), Config().get_results_path()
        sources, selection = group_chooser_sp_vp_standard([f"d{i}" for i in range(1, 11)])
        counts = {}
        flows = tempfile.TemporaryDirectory()
        try:
            setup_flow("units_test", FAMILIES, flows_path=flows.name)
            for u in [u for u in self.units if u["kind"] == "flow"]:
                p = yaml.safe_load(open(u["command"][2]))
                p.pop("recipes_file", None)
                if True:
                    builder = SelfVPFlow(dict(p, flow_name="units_test", stl10_dir=p.get("stl10_dir") and flows.name,
                                              creation_style="exist-ok", levels=p.get("levels"),
                                              encoders=p.get("encoders", []), r1=p.get("r1", []),
                                              transfers=p.get("transfers", []), sp_max_demos=None))
                    builder.selections = {c["pack"]: dict(selection, _sources=sources)
                                          for c in builder.configs.values()}
                    entries, _ = builder.build()
                    counts[u["name"]] = len(builder.vp_runs) + len(builder.sel_runs)
        finally:
            flows.cleanup()
            Config().set_exprun_path(saved[0])
            Config().set_results_path(pathlib.Path(saved[1]).expanduser())
        self.assertTrue(all(counts.values()), [n for n, c in counts.items() if not c])
        # phase 5: 2 R1 + 16 recipes per configuration, each with its _sel stage, seed 0
        self.assertEqual(counts["p5-calibration-so101-side"], 2 * (2 + 16))


if __name__ == "__main__":
    unittest.main()
