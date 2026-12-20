"""driver04.py (PLAN-Norris-2026-12-18-Weekend, sections 6 and 7): the GPU track of Norris 04, the driver of Norris 03
(driver03.py: the ledger, the units, the process trees, the GPUs, "the GPUs never wait", the STOP file) with:

- the workspace Norris_04, <work> = build/norris_04, <out> = results/runs/norris-04;
- the units of the tiers, in the order of section 6; a tier ends with its checkpoint unit (checkpoint04.py);
- the tiers whose packs and code exist. The units of a later tier are added when its code is written: units.yaml is
  then made again from make(), the old one kept as units.yaml.<n> (the ledger is by unit name, so nothing done is
  redone);
- the commit also adds the store (results/store), which the checkpoints append to.

The tiers have numbers for the driver of 2026-12-09 (TIERS: number -> name of section 6).

usage: python driver04.py [--no-git] [--once] [--dry-run] [--reset UNIT ...]"""
import argparse
import csv
import pathlib
import subprocess
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_2026_12_17_norris_03"))
sys.path.insert(0, str(HERE))
import driver03 as d3  # noqa: E402
import make_a10  # noqa: E402
import techniques  # noqa: E402
import transform_pack as tp  # noqa: E402

nd = d3.nd
d3.HERE = HERE                                     # the STOP file runs this run's checkpoint04.py partial
d3.WORKSPACE = "Norris_04"
d3.WORK = d3.PAPER / "build" / "norris_04"
d3.OUT = d3.PAPER / "results" / "runs" / "norris-04"
d3.PLAN = "design/PLAN-Norris-2026-12-18-Weekend.md"
d3.PROGRESS = "design/PROGRESS-Norris-2026-12-18-Weekend.md"
d3.CALIBRATION = d3.PAPER / "results" / "runs" / "norris-02" / "calibration.yaml"
d3.SETTINGS = dict(d3.SETTINGS, workspace="Norris_04")
d3.NEW7 = []                                       # every pack of the tiers so far exists and passed its check
STORE = "results/store"

TIERS = {1: "AC", 2: "A1", 3: "A2", 4: "A3", 5: "A4", 6: "A5", 7: "A6", 8: "A7", 9: "A8", 10: "A9", 11: "A10",
         12: "A11", 13: "B1", 14: "B2", 15: "B3", 16: "B4", 18: "B6", 19: "B7", 20: "B8", 21: "B9"}
# section 6.1: the planned wall hours with 4 GPUs, and GPU-hours
PLANNED = {"source": "PLAN-Norris-2026-12-18-Weekend section 6 (AC: the estimate of Norris 03b)"}
PLANNED.update({t: {"wall_hours": w, "gpu_hours": g} for t, (w, g) in
                {1: (5.4, 23.3), 2: (1.0, 3.1), 3: (7.1, 22.1), 4: (5.0, 15.6), 5: (4.0, 12.5), 6: (6.4, 19.8),
                 7: (3.0, 9.2), 8: (0.3, 0.9), 9: (2.8, 8.7), 10: (5.7, 17.6), 11: (3.9, 12.0), 12: (2.4, 7.5),
                 13: (3.4, 10.5), 14: (4.0, 12.5), 15: (4.1, 12.8), 16: (5.6, 17.3), 18: (0.7, 2.3),
                 19: (5.3, 16.5), 20: (5.2, 16.0), 21: (3.4, 10.4)}.items()})
d3.PLANNED = PLANNED

HUBS = ["al5d-real", "panda", "so101-side", "ur5-asu"]
# section 4.9: CropSim, the configurations in the order of tier AC and their same-robot partners
CROPSIM = {"ur5-cropped": ["ur5", "ur5-asu"], "franka-sim": ["panda", "franka-toto", "franka-taco"],
           "ur5-sim": ["ur5", "ur5-asu", "ur5-cropped"]}
OWN_COPIED = ["ur5-cropped"]                       # b-own-ur5-cropped of Norris 03b, copied (section 4.1)
# section 5, Q1: the real sources of the transfer map into al5d-sim2-close (al5d-real -> it is a control of Norris 03)
MAP_REAL = ["al5d-real", "so101-side", "koch-laptop", "panda", "aloha-high", "ur5", "ur5-asu", "franka-toto",
            "franka-taco", "xarm7-ucsd", "cobotta-lsmo"]
SECOND = ["so101-up", "koch-phone", "aloha-low"]
A6_REAL = {"panda-twinbg": ["panda"], "so101-side-twinbg": ["so101-side"], "panda-synth-photo": ["panda"],
           "aloha-sim": ["aloha-high"]}   # 6.5: the order of A6
A8_NEW = ["panda-azure", "panda-kinect", "panda-orb"]
PANDA_FAMILY = ["panda", "franka-toto", "franka-taco"] + A8_NEW   # 24 directed pairs with a new configuration
LINEUP = ["panda", "fr3", "ur5e", "xarm7", "lite6", "iiwa", "gen3", "sawyer", "so101", "koch", "vx300s"]   # 4.4   # Q2: the second cameras
EXISTING = {("so101-up", "so101-side"), ("so101-side", "so101-up")}
# section 4.8, A11: the SO-101 community datasets of pass A, and the files of the two choices
SO101_A11 = ["so101-c1", "so101-c3", "so101-c5"]
SO101_FAMILY = ["so101-side", "so101-up"]
SO101_B9 = ["so101-c2", "so101-c4"]
# section 4.4, B3: the variants of the line-up (render_lineup.VARIANTS)
VARIANTS = ["panda-lineup-colorur5e", "ur5e-lineup-colorpanda", "panda-lineup-grey", "xarm7-lineup-grey",
            "iiwa-lineup-grey", "panda-lineup-lockj3", "panda-lineup-links080", "panda-lineup-links125"]
# section 4.5 and 6.2, B4: the twins not made in A6 and panda-synth-dr, each with its real robot
TWIN_ROBOTS = ["panda", "so101-side", "koch-laptop", "aloha-high"]
B4_REAL = {"panda-twin": ["panda"], "so101-side-twin": ["so101-side"], "koch-laptop-twin": ["koch-laptop"],
           "koch-laptop-twinbg": ["koch-laptop"], "aloha-high-twin": ["aloha-high"],
           "aloha-high-twinbg": ["aloha-high"], "panda-synth-dr": ["panda"]}
CANDIDATES = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer/results/runs/norris-04/candidates"   # their controls of Norris 02


def q1_pairs():
    return [(s, "al5d-sim2-close") for s in MAP_REAL if s != "al5d-real"]


def q2_pairs():
    pairs = [p for c in SECOND for h in HUBS for p in ((c, h), (h, c))]
    return [p for p in pairs if p not in EXISTING]


# section 5, E0: the 20 pairs among the 8 configurations of 4.7, in their second split: the 8 C5 directions,
# al5d-sim2-close <-> al5d-real, and the pairs into ur5-asu or al5d-real with r_G nearest to 1 (from
# results/runs/norris-03/paper/six_arms/transfer_distance.csv; only 8 such pairs were measured: deviation 5)
E0_CONFIGS = ["al5d-real", "panda", "so101-side", "ur5-asu", "ur5", "franka-toto", "franka-taco", "al5d-sim2-close"]
E0_PAIRS = [("panda", "franka-toto"), ("franka-toto", "panda"), ("panda", "franka-taco"), ("franka-taco", "panda"),
            ("franka-toto", "franka-taco"), ("franka-taco", "franka-toto"), ("ur5", "ur5-asu"), ("ur5-asu", "ur5"),
            ("al5d-sim2-close", "al5d-real"), ("al5d-real", "al5d-sim2-close"),
            ("al5d-real", "ur5-asu"), ("so101-side", "al5d-real"), ("franka-taco", "al5d-real"), ("ur5", "al5d-real"),
            ("ur5-asu", "al5d-real"), ("franka-toto", "al5d-real"), ("panda", "ur5-asu"), ("so101-side", "ur5-asu")]


def a2_packs():
    """section 6.5, A2: strength 2 of all factors, so101-side before panda; then strengths 1 and 3 of both; then
    strength 2 of al5d-real and ur5-asu"""
    order = [(h, f, 2) for h in ("so101-side", "panda") for f in tp.FACTORS]
    order += [(h, f, s) for h in ("so101-side", "panda") for s in (1, 3) for f in tp.FACTORS]
    order += [(h, f, 2) for h in ("al5d-real", "ur5-asu") for f in tp.FACTORS]
    return [tp.name(*p) for p in order if not (p[0] == "ur5-asu" and p[1] == "background")]


def cropsim_pairs(config):
    return [p for partner in CROPSIM[config] for p in ((config, partner), (partner, config))]


class Units04(d3.Units03):
    def checkpoint(self, tier, needs):
        return self.add(f"{TIERS[tier]}-checkpoint", tier, tier,
                        [d3.PYTHON, str(HERE / "checkpoint04.py"), TIERS[tier]], needs=needs)

    def make(self):
        copy = self.add("A0-copy-encoders", 1, 1, [d3.PYTHON, str(HERE / "copy_encoders04.py")])
        # tier AC (section 4.9): for each configuration ft-b4, generic, (own), then its pairs with the four kinds
        tier, done = [], {}
        for c in CROPSIM:
            own = None if c in OWN_COPIED else self.flow(
                f"AC-own-{c}", 1, {"configs": [c], "encoders": ["vgg19", "vit"], "r1": ["vgg19", "vit"]},
                needs=[copy])
            first = [own] if own else [copy]
            ft = self.flow(f"AC-ft-b4-{c}", 1, {"configs": [c], "encoders": d3.KINDS4, "b4": [c]}, needs=first)
            generic = self.flow(f"AC-generic-{c}", 1, {"configs": [c], "generic": [c]}, needs=[copy])
            done[c] = first + [ft]
            tier += ([own] if own else []) + [ft, generic]
            for p in CROPSIM[c]:
                needs = list(dict.fromkeys(done[c] + done.get(p, [copy])))
                tier.append(self.pair_unit(f"AC-pairs-{c}-{p}", 1, [(c, p), (p, c)], d3.KINDS4, needs))
        self.checkpoint(1, [copy] + tier)
        # tier A1 (section 5): Q1 into al5d-sim2-close, then Q2, one unit per configuration, vgg19 and vit
        a1 = [self.pair_unit("A1-q1-into-al5d-sim2-close", 2, q1_pairs(), ["vgg19", "vit"], [copy])]
        for c in SECOND:
            a1.append(self.pair_unit(f"A1-q2-{c}", 2, [p for p in q2_pairs() if c in p], ["vgg19", "vit"], [copy]))
        self.checkpoint(2, a1)
        # tier A2 (section 6.1): each transform as a target (R1 vgg19 and vit), then from all 4 hubs (vgg19)
        a2 = []
        for name in a2_packs():
            a2.append(self.flow(f"A2-target-{name}", 3, {"configs": [name], "r1": ["vgg19", "vit"]},
                                needs=[copy], needs_gate=[f"PACK:{name}"]))
            a2.append(self.pair_unit(f"A2-pairs-{name}", 3, [(h, name) for h in HUBS], ["vgg19"], [copy]))
        self.checkpoint(3, a2)
        # tier A3 (section 6.1): the 8 own units of the second split, then the E0 pairs (vgg19, vit)
        own2 = {c: self.flow(f"A3-own-{c}-split2", 4, {"configs": [f"{c}-split2"], "encoders": ["vgg19", "vit"],
                                                         "r1": ["vgg19", "vit"]}, needs_gate=[f"PACK:{c}-split2"])
                for c in E0_CONFIGS}
        a3 = list(own2.values())
        for s, t in E0_PAIRS:
            a3.append(self.pair_unit(f"A3-pair-{s}-{t}", 4, [(f"{s}-split2", f"{t}-split2")], ["vgg19", "vit"],
                                     [own2[s], own2[t]]))
        self.checkpoint(4, a3)
        # tier A4 (section 6.1): each technique pack of the target as a target (R1), then from the pair's source with
        # the kind selected in Norris 03
        a4 = []
        for s, t, tech, kind in techniques.a4_packs():
            n = techniques.name(t, tech, s)
            a4.append(self.flow(f"A4-target-{n}", 5, {"configs": [n], "r1": ["vgg19", "vit"]},
                                needs=[copy], needs_gate=[f"PACK:{n}"]))
            a4.append(self.pair_unit(f"A4-pair-{n}", 5, [(s, n)], [kind], [copy]))
        self.checkpoint(5, a4)
        # tier A5 (section 6.1): the 11 arms of the line-up (light), their matrix (vgg19), then their hub edges
        lineup = [f"{arm}-lineup" for arm in LINEUP]
        light = {c: self.flow(f"A5-light-{c}", 6, {"configs": [c], "encoders": ["vgg19"], "r1": ["vgg19", "vit"]},
                              needs_gate=[f"PACK:{c}"]) for c in lineup}
        a5 = list(light.values())
        for s in lineup:
            a5.append(self.pair_unit(f"A5-matrix-from-{s}", 6, [(s, t) for t in lineup if t != s], ["vgg19"],
                                     [light[s]]))
        for c in lineup:
            a5.append(self.pair_unit(f"A5-hubs-{c}", 6, [p for h in HUBS for p in ((c, h), (h, c))], ["vgg19"],
                                     [light[c], copy]))
        self.checkpoint(6, a5)
        # tier A6 (6.1, 6.5): own units of the two twins on the background and the two simulations, then
        # twin <-> real (vgg19, vit) and the hub edges (vgg19); a pair that is both runs once, with twin <-> real
        a6 = self.family_tier("A6", 7, A6_REAL, copy)
        self.checkpoint(7, a6)
        # tier A7 (6.1): the CropSim configurations to and from each hub, without AC's same-robot pairs (vgg19)
        a7 = []
        for c in CROPSIM:
            pairs = [p for h in HUBS if h not in CROPSIM[c] for p in ((c, h), (h, c))]
            a7.append(self.pair_unit(f"A7-hubs-{c}", 8, pairs, ["vgg19"], [copy]))
        self.checkpoint(8, a7)
        # tier A8 (6.1): the DREAM real cameras (own), the pairs within the Panda family (vgg19, vit), hub edges
        a8 = self.family_tier("A8", 9, {c: PANDA_FAMILY for c in A8_NEW}, copy)
        self.checkpoint(9, a8)
        # tier A9 (6.1): strength 2 of the 8 factors of so101-side and panda as sources (light), each to its parent
        # and to the other 3 hubs (vgg19)
        a9 = []
        for hub in ["so101-side", "panda"]:
            for factor in tp.FACTORS:
                n = tp.name(hub, factor, 2)
                light = self.flow(f"A9-light-{n}", 10, {"configs": [n], "encoders": ["vgg19"], "r1": ["vgg19", "vit"]},
                                  needs_gate=[f"PACK:{n}"])
                a9 += [light, self.pair_unit(f"A9-pairs-{n}", 10, [(n, h) for h in HUBS], ["vgg19"], [light, copy])]
        self.checkpoint(10, a9)
        # tier A10 (4.3): only once select_a10.py has chosen the techniques at the A4 checkpoint (it writes the choice
        # and the RELOAD file): the source packs (a CPU unit), then a light unit of the selected kind and the pair
        if make_a10.CHOICE.exists():
            packs = self.add("A10-make-packs", 11, 11, [d3.PYTHON, str(HERE / "make_a10.py"), "A10"])
            a10 = [packs]
            for i, s, t, tech, kind, n in make_a10.source_packs("A10"):
                light = self.flow(f"A10-light-{n}", 11, {"configs": [n], "encoders": [kind], "r1": ["vgg19", "vit"]},
                                  needs=[packs], needs_gate=[f"PACK:{n}"])
                a10 += [light, self.pair_unit(f"A10-pair-{n}", 11, [(n, t)], [kind], [light, copy])]
            self.checkpoint(11, a10)
        # tier A11 (4.8): once both choices exist: light units of so101-c1, -c3, -c5 and of the two cameras of the DROID
        # lab of pass A; pairs (vgg19) within the SO-101 family (so101-side, so101-up and each other) and, for DROID,
        # between the two cameras and with panda; then the hub edges not among them
        if (CANDIDATES / "so101_choice.yaml").exists() and (CANDIDATES / "droid_choice.yaml").exists():
            self.checkpoint(12, self.a11(copy))
        # pass B (6.2), the tiers whose packs exist; B2, B3, B6 and pairs 13-14 of B8 are added when their packs are made
        self.pass_b(copy)
        for unit in self.units:
            unit["expects"] = [str(e) for e in unit["expects"]]
            unit["command"] = [str(c) for c in unit["command"]]
        return self.units

    def pass_b(self, copy):
        # tier B1 (6.2): strengths 1 and 3 of al5d-real and ur5-asu as targets (R1), each from all 4 hubs (vgg19), as A2
        b1 = []
        for name in b1_packs():
            b1.append(self.flow(f"B1-target-{name}", 13, {"configs": [name], "r1": ["vgg19", "vit"]},
                                needs=[copy], needs_gate=[f"PACK:{name}"]))
            b1.append(self.pair_unit(f"B1-pairs-{name}", 13, [(h, name) for h in HUBS], ["vgg19"], [copy]))
        self.checkpoint(13, b1)
        # tier B2 (6.2): the techniques of B2 as targets (R1), each from the pair's source with its kind, as A4
        b2 = []
        for s, t, tech, kind in techniques.b2_packs():
            n = techniques.name(t, tech, s)
            b2.append(self.flow(f"B2-target-{n}", 14, {"configs": [n], "r1": ["vgg19", "vit"]},
                                needs=[copy], needs_gate=[f"PACK:{n}"]))
            b2.append(self.pair_unit(f"B2-pair-{n}", 14, [(s, n)], [kind], [copy]))
        self.checkpoint(14, b2)
        # tier B3 (6.2, section 5 E2): the 8 variants (light), each <-> its base arm and 2 other arms, then the
        # hub edges (vgg19)
        light = {v: self.flow(f"B3-light-{v}", 15, {"configs": [v], "encoders": ["vgg19"], "r1": ["vgg19", "vit"]},
                              needs_gate=[f"PACK:{v}"]) for v in VARIANTS}
        b3 = list(light.values())
        for v in VARIANTS:
            b3.append(self.pair_unit(f"B3-pairs-{v}", 15, [p for o in variant_partners(v) for p in ((v, o), (o, v))],
                                     ["vgg19"], [light[v], copy]))
        for v in VARIANTS:
            b3.append(self.pair_unit(f"B3-hubs-{v}", 15, hub_edges(v, []), ["vgg19"], [light[v], copy]))
        self.checkpoint(15, b3)
        # tier B4 (6.2, section 5 E3): own units of the other twins and panda-synth-dr, twin <-> real (vgg19, vit),
        # hub edges (vgg19), as A6; then each twin to the other twins of its kind (vgg19)
        b4 = self.family_tier("B4", 16, B4_REAL, copy)
        for s, t in twin_pairs():
            needs = [f"B4-own-{c}" for c in (s, t) if c in B4_REAL] + [copy]
            b4.append(self.pair_unit(f"B4-twins-{s}-{t}", 16, [(s, t)], ["vgg19"], needs))
        self.checkpoint(16, b4)
        # tier B6 (6.2): xarm7-utokyo (own), its pair with xarm7-ucsd (vgg19, vit) and its hub edges, as A8
        self.checkpoint(18, self.family_tier("B6", 18, {"xarm7-utokyo": ["xarm7-ucsd"]}, copy))
        # tier B7 (6.2): strength 2 of al5d-real (8) and ur5-asu (7) as sources (light), to its parent and the other
        # 3 hubs (vgg19), as A9
        b7 = []
        for n in b7_packs():
            light = self.flow(f"B7-light-{n}", 19, {"configs": [n], "encoders": ["vgg19"], "r1": ["vgg19", "vit"]},
                              needs_gate=[f"PACK:{n}"])
            b7 += [light, self.pair_unit(f"B7-pairs-{n}", 19, [(n, h) for h in HUBS], ["vgg19"], [light, copy])]
        self.checkpoint(19, b7)
        # tier B8 (4.3), pairs 1-12: the second technique of A4 at the source, as A10
        if make_a10.CHOICE.exists():
            packs = self.add("B8-make-packs", 20, 20, [d3.PYTHON, str(HERE / "make_a10.py"), "B8"])
            b8 = [packs]
            for i, s, t, tech, kind, n in make_a10.source_packs("B8"):
                light = self.flow(f"B8-light-{n}", 20, {"configs": [n], "encoders": [kind], "r1": ["vgg19", "vit"]},
                                  needs=[packs], needs_gate=[f"PACK:{n}"])
                b8 += [light, self.pair_unit(f"B8-pair-{n}", 20, [(n, t)], [kind], [light, copy])]
            self.checkpoint(20, b8)
        # tier B9 (4.8): so101-c2, so101-c4 and the two DROID labs not of pass A (light), their pairs within the
        # SO-101 family and among all DROID cameras (vgg19), then the hub edges not among them
        if (CANDIDATES / "so101_choice.yaml").exists() and (CANDIDATES / "droid_choice.yaml").exists():
            self.checkpoint(21, self.b9(copy))

    def b9(self, copy):
        choice = yaml.safe_load(open(CANDIDATES / "droid_choice.yaml"))
        related = b9_related([f"droid-{lab.lower()}-{e}" for lab in choice["chosen"] for e in ("ext1", "ext2")],
                             choice["pass_a"].lower())
        light = {c: self.flow(f"B9-light-{c}", 21, {"configs": [c], "encoders": ["vgg19"], "r1": ["vgg19", "vit"]},
                              needs_gate=[f"PACK:{c}"]) for c in related}
        units, seen = list(light.values()), []
        for c in related:
            pairs = [p for p in family_pairs([c], related) if p not in seen]
            seen += pairs
            new = {x for p in pairs for x in p if x in light}
            units.append(self.pair_unit(f"B9-pairs-{c}", 21, pairs, ["vgg19"], [light[x] for x in sorted(new)] + [copy]))
        for c in related:
            edges = [p for p in hub_edges(c, seen) if p not in seen]
            seen += edges
            units.append(self.pair_unit(f"B9-hubs-{c}", 21, edges, ["vgg19"], [light[c], copy]))
        return units

    def a11(self, copy):
        lab = yaml.safe_load(open(CANDIDATES / "droid_choice.yaml"))["pass_a"].lower()
        droid = [f"droid-{lab}-ext1", f"droid-{lab}-ext2"]
        related = a11_related(droid)
        light = {c: self.flow(f"A11-light-{c}", 12, {"configs": [c], "encoders": ["vgg19"], "r1": ["vgg19", "vit"]},
                              needs_gate=[f"PACK:{c}"]) for c in related}
        units, seen = list(light.values()), []
        for c in related:
            pairs = [p for p in family_pairs([c], related) if p not in seen]
            seen += pairs
            new = {x for p in pairs for x in p if x in light}
            units.append(self.pair_unit(f"A11-pairs-{c}", 12, pairs, ["vgg19"], [light[x] for x in sorted(new)] + [copy]))
        for c in related:
            edges = [p for p in hub_edges(c, seen) if p not in seen]
            seen += edges
            units.append(self.pair_unit(f"A11-hubs-{c}", 12, edges, ["vgg19"], [light[c], copy]))
        return units

    def family_tier(self, prefix, tier, related, copy):
        """own units of the new configurations (vgg19, vit), then per configuration its pairs with the related ones
        (vgg19, vit) and its hub edges not among them (vgg19)"""
        own = {c: self.flow(f"{prefix}-own-{c}", tier, {"configs": [c], "encoders": ["vgg19", "vit"],
                                                         "r1": ["vgg19", "vit"]}, needs_gate=[f"PACK:{c}"])
               for c in related}
        units, seen = list(own.values()), []
        for c in related:
            new_first = [r for r in related if r in related[c]]
            needs = [own[c]] + [own[r] for r in new_first if r != c] + [copy]
            pairs = [p for p in family_pairs([c], related) if p not in seen]
            seen += pairs
            units.append(self.pair_unit(f"{prefix}-pairs-{c}", tier, pairs, ["vgg19", "vit"], needs))
        for c in related:
            edges = [p for p in hub_edges(c, seen) if p not in seen]
            seen += edges
            units.append(self.pair_unit(f"{prefix}-hubs-{c}", tier, edges, ["vgg19"], [own[c], copy]))
        return units


def family_pairs(new, related):
    """the directed pairs of each new configuration with its related ones (both directions), each pair once"""
    out = []
    for c in new:
        for r in related[c]:
            if r != c:
                out += [p for p in ((c, r), (r, c)) if p not in out]
    return out


def a11_related(droid):
    """the related configurations of each new configuration of A11 (section 4.8)"""
    related = {c: SO101_FAMILY + [o for o in SO101_A11 if o != c] for c in SO101_A11}
    related.update({c: ["panda"] + [o for o in droid if o != c] for c in droid})
    return related


def b1_packs():
    """tier B1: strengths 1 and 3 of al5d-real and ur5-asu (ur5-asu has no background transform), 30 packs"""
    return [tp.name(h, f, s) for h in ("al5d-real", "ur5-asu") for s in (1, 3) for f in tp.FACTORS
            if not (h == "ur5-asu" and f == "background")]


def b7_packs():
    """tier B7: strength 2 of al5d-real (8) and ur5-asu (7)"""
    return [tp.name(h, f, 2) for h in ("al5d-real", "ur5-asu") for f in tp.FACTORS
            if not (h == "ur5-asu" and f == "background")]


def variant_partners(v):
    """section 5, E2: a variant's base arm and 2 other arms, the next two after the base in the line-up order"""
    arm = v.split("-lineup-")[0]
    i = LINEUP.index(arm)
    return [f"{a}-lineup" for a in (arm, LINEUP[(i + 1) % len(LINEUP)], LINEUP[(i + 2) % len(LINEUP)])]


def twin_pairs():
    """tier B4, 'twin -> the other twins' (section 5, 24 pairs): each twin to the other 3 twins of its kind (-twin
    among -twin, -twinbg among -twinbg)"""
    out = []
    for suffix in ("-twin", "-twinbg"):
        twins = [r + suffix for r in TWIN_ROBOTS]
        out += [(s, t) for s in twins for t in twins if s != t]
    return out


def b9_related(droid, pass_a_lab):
    """the related configurations of each new configuration of B9 (section 5): the SO-101 family for so101-c2 and
    -c4; all other DROID cameras and panda for the cameras of the labs not of pass A"""
    so101 = SO101_FAMILY + [f"so101-c{i}" for i in range(1, 6)]
    related = {c: [o for o in so101 if o != c] for c in SO101_B9}
    related.update({c: ["panda"] + [o for o in droid if o != c] for c in droid if f"droid-{pass_a_lab}-" not in c})
    return related


def hub_edges(c, skip):
    return [p for h in HUBS for p in ((c, h), (h, c)) if p not in skip]


def remake_units(work):
    """units.yaml from make(); the old one kept as units.yaml.<n> when it differs (a tier was added)"""
    path = pathlib.Path(work) / "units.yaml"
    new = Units04(work, d3.OUT, d3.SETTINGS).make()
    if path.exists():
        old = yaml.safe_load(open(path))
        if [u["name"] for u in old] == [u["name"] for u in new]:
            return None
        n = 1
        while path.with_name(f"units.yaml.{n}").exists():
            n += 1
        path.rename(path.with_name(f"units.yaml.{n}"))
    return new


def pack_state(config):
    """the gate PACK:<config> of a pack made by this run: True when it passed its checks and is in the datasets
    yaml, "skip" when it failed them (register.py), else waiting"""
    for row in csv.DictReader(open(d3.PAPER / "results" / "store" / "configs.csv")):
        if row["name"] == config and row["run"] == "norris-04" and row["label_check"] == "fail":
            return "skip"
    known = yaml.safe_load(open(d3.DATASETS_YAML))["configs"]
    return True if config in known and "L1" in known[config]["levels"] else "waiting"


class Driver04(d3.Driver03):
    def __init__(self, git=True):
        work = d3.WORK
        units = remake_units(work)
        d3.Driver.__init__(self, work, d3.OUT, git=git, settings=d3.SETTINGS, units=units, report=False)

    def gate(self, gate):
        kind, _, config = gate.partition(":")
        if kind == "PACK":
            return pack_state(config)
        return super().gate(gate)

    def after(self, unit, event):
        """after every unit: the units of a tier whose code was added since the start (the file <work>/RELOAD,
        written by the agent), counted only where their packs exist"""
        super().after(unit, event)
        reload = self.work / "RELOAD"
        if reload.exists():
            reload.unlink()
            new = remake_units(self.work)
            if new is not None:
                old = {u["name"]: u for u in self.units}
                for u in new:
                    u["stages"] = old[u["name"]]["stages"] if u["name"] in old else \
                        d3.count_known(u, self.work, self.log)
                yaml.safe_dump(new, open(self.work / "units.yaml", "w"), sort_keys=False)
                self.units = yaml.safe_load(open(self.work / "units.yaml"))
                self.log(f"units reloaded: {len(self.units)} units")

    def commit(self, message):
        if not self.git:
            return
        paths = [d3.PROGRESS] + [p for p in (str(self.out.relative_to(self.paper)), STORE) if (self.paper / p).exists()]
        git = lambda *args: subprocess.run(["git", "-C", str(self.paper), *args], capture_output=True, text=True)  # noqa: E731
        git("add", *paths)
        git("commit", "-m", f"Norris 04: {message}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
        plan = git("rev-parse", f"HEAD:{d3.PLAN}").stdout.strip()
        if git("pull", "--rebase", "origin", "main").returncode != 0:
            git("rebase", "--abort")
            self.ledger.write("-", "push-failed", count=self.push_failures + 1)
        amended = plan != git("rev-parse", f"HEAD:{d3.PLAN}").stdout.strip()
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
            self.stop(f"the pull brought a change of {d3.PLAN}: do its amendments (section 0), then restart")

    def progress(self, note=None):
        """section 10: the progress file of Norris 03 with the names of this run's tiers; the sections the agent
        writes (Notices, The CPU track, Resumes, Deviations) are kept"""
        super().progress(note)
        path = self.paper / d3.PROGRESS
        text = path.read_text().replace("# PROGRESS-Norris-2026-12-17: the run of PLAN-Norris-2026-12-17",
                                        "# PROGRESS-Norris-2026-12-18-Weekend: the run of PLAN-Norris-2026-12-18-Weekend")
        states = {u["name"]: self.ledger.state(u["name"]) for u in self.units}
        head, _, rest = text.partition("\n## Checkpoints\n")
        body, _, tail = rest.partition("\n## Gates\n")
        lines = []
        for t in sorted({u["tier"] for u in self.units}):
            us = [u for u in self.units if u["tier"] == t and not u["name"].endswith("-checkpoint")]
            word = "COMPLETE" if states.get(f"{TIERS[t]}-checkpoint") == "done" else "not reached"
            lines.append(f"- **Tier {TIERS[t]}** (driver tier {t}): {word}; units "
                         f"{sum(states[u['name']] == 'done' for u in us)} / {len(us)} done. See `results/runs/norris-04/SUMMARY.md`.")
        gates_end = tail.find("\n## Units\n")
        text = head + "\n## Checkpoints\n\n" + "\n".join(lines) + "\n" + tail[gates_end:]
        path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-git", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reset", nargs="+", metavar="UNIT")
    parser.add_argument("--reason", default="reset by hand")
    a = parser.parse_args()
    if a.dry_run:
        for u in Units04(d3.WORK / "dry", d3.OUT, d3.SETTINGS).make():
            print(TIERS[u["tier"]], u["name"], "needs", u["needs"])
        print(len(q1_pairs()), "Q1 pairs;", len(q2_pairs()), "Q2 pairs")
        sys.exit()
    driver = Driver04(git=not a.no_git)
    if a.reset:
        driver.reset(a.reset, a.reason)
    else:
        driver.loop(once=a.once)
