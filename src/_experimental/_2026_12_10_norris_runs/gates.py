"""gates.py (PLAN-Norris-2026-12-09, W9): the gates G1 and G2 of section 3.3, from the result
files, on vp_testing, mlp, K = all. Writes <out>/GATES.yaml with the numbers behind each outcome.

- G1, the upper reference: per configuration of REAL5 at L1, the own encoder of the target
  (own_encoder.yaml) against the better R1: the ratio at most 0.95 in the mean over the seeds and
  in every seed. holds on at least 3 of REAL5, otherwise fails.
- G2, the controls (phase 7): broken when, for 3 or more of REAL5, the best C1 encoder (over the
  four kinds, the mean over the seeds) has an error more than 10 % above the target's own encoder
  of the same kind. Otherwise view-ok when, in at least 2 of the 6 directions of C2, one of the
  four kinds beats the better R1 (bootstrap.compare: "A beats B"); otherwise view-fails.

usage: python gates.py <workspace> <out>   (reads <out>/own_encoder.yaml for G1)"""
import pathlib
import sys

import yaml

import bootstrap
import collect

REAL5 = ["al5d-real", "so101-side", "koch-laptop", "panda", "aloha-high"]
KINDS = ["vgg19", "vit", "ft-vgg19", "ft-vit"]
C2 = [("so101-side", "so101-up"), ("so101-up", "so101-side"), ("koch-laptop", "koch-phone"),
      ("koch-phone", "koch-laptop"), ("aloha-high", "aloha-low"), ("aloha-low", "aloha-high")]
LEVEL = "L1"


def seed_errors(table, method, config, level=LEVEL):
    """seed -> the error of a method (mlp, K = all, vp_testing)"""
    e = collect.errors(table, configuration=config, level=level, method=method, regressor="mlp",
                       k_all=True, split="test")
    return e.set_index("seed")["rmse"].to_dict()


def better_r1(table, config, level=LEVEL):
    """seed -> the error of the R1 with the lower mean over the seeds"""
    candidates = [seed_errors(table, r1, config, level) for r1 in bootstrap.R1]
    candidates = [c for c in candidates if c]
    return min(candidates, key=lambda c: sum(c.values()) / len(c)) if candidates else {}


def g1(table, own):
    """the outcome of G1 and its numbers"""
    rows = {}
    for config in REAL5:
        method = own.get(config, {}).get(LEVEL)
        e_own, e_r1 = seed_errors(table, method, config) if method else {}, better_r1(table, config)
        seeds = sorted(set(e_own) & set(e_r1))
        if not seeds:
            continue
        mean = sum(e_own[s] for s in seeds) / sum(e_r1[s] for s in seeds)
        per_seed = [e_own[s] / e_r1[s] for s in seeds]
        rows[config] = {"own": method, "ratio": round(mean, 4), "seed_ratios": [round(r, 4) for r in per_seed],
                        "holds": bool(mean <= 0.95 and max(per_seed) <= 0.95)}
    count = sum(r["holds"] for r in rows.values())
    return {"outcome": "holds" if count >= 3 else "fails", "configurations_holding": count, "rows": rows}


def mean(errors):
    return sum(errors.values()) / len(errors) if errors else None


def g2(table, beats):
    """the outcome of G2 and its numbers; beats(source, target, kind): the control encoder of
    the kind from source beats the better R1 on target"""
    c1 = {}
    for config in REAL5:
        halves = {kind: mean(seed_errors(table, f"half-{kind}", config)) for kind in KINDS}
        halves = {kind: e for kind, e in halves.items() if e is not None}
        if not halves:
            continue
        kind = min(halves, key=halves.get)
        own = mean(seed_errors(table, kind, config))
        c1[config] = {"kind": kind, "half": round(halves[kind], 5), "own": own and round(own, 5),
                      "ratio": own and round(halves[kind] / own, 4),
                      "worse": bool(own is not None and halves[kind] > 1.10 * own)}
    broken = sum(r["worse"] for r in c1.values())
    directions = {f"{s} -> {t}": [kind for kind in KINDS if beats(s, t, kind)] for s, t in C2}
    succeeding = sum(bool(kinds) for kinds in directions.values())
    outcome = "broken" if broken >= 3 else "view-ok" if succeeding >= 2 else "view-fails"
    return {"outcome": outcome, "c1_worse": broken, "c1": c1, "c2_succeeding": succeeding,
            "c2": directions}


def bootstrap_beats(workspace, table):
    def beats(source, target, kind):
        method = f"control-{kind}-from-{source}"
        r1, _ = bootstrap.better(table, bootstrap.R1, target, LEVEL, None, True)
        if r1 is None or not seed_errors(table, method, target):
            return False
        return bootstrap.compare_methods(workspace, table, method, r1, target, LEVEL, None, True)["beats"]
    return beats


if __name__ == "__main__":
    workspace, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table = collect.collect(workspace)
    path = out / "GATES.yaml"
    gates = yaml.safe_load(open(path)) if path.exists() else {}
    own_path = out / "own_encoder.yaml"
    if own_path.exists():
        gates["G1"] = g1(table, yaml.safe_load(open(own_path)))
    if any(m.startswith("half-") for m in table["method"].unique()):
        gates["G2"] = g2(table, bootstrap_beats(workspace, table))
    yaml.safe_dump(gates, open(path, "w"), sort_keys=False)
    print(yaml.safe_dump({gate: value["outcome"] for gate, value in gates.items()}))
