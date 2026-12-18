"""pair_table.py (PLAN-Norris-2026-12-18-Weekend, section 7.1, steps 2 and 3): the pair table of this run.

For every directed pair measured in Norris_04 (a method control-<kind>-from-<source> or transfer-<kind>-from-<source>
on a target): the kind chosen on the selection split among those measured, r_G and r_T, the errors, as
analysis/transfer_distance.py computes them (analysis/evaluation.py, with NORRIS_STAGE and
NORRIS_RES3=norris-03,norris-04), at K = all, 20 and 100; the experiment, the split (1, or 2 for -split2) and the K;
then the paired block bootstrap over the test episodes (bootstrap.py of Norris 02, on Norris_04) of the selected kind
against the generic encoder, the interval low-high.

The rows of norris-04 in <store>/pairs.csv are replaced at every checkpoint (the rows of the other runs are not
touched); a pair that cannot be computed yet (its target without both R1 at 3 seeds) is left out and listed in
<out>/pairs/not_yet.csv.

usage: python pair_table.py"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
OUT = PAPER / "results" / "runs" / "norris-04"
STORE = PAPER / "results" / "store"
FLOWS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows/Norris_04")
PREV = HERE.parent / "_2026_12_10_norris_runs"
os.environ.setdefault("NORRIS_STAGE", tempfile.mkdtemp())
os.environ["NORRIS_RES3"] = "norris-03,norris-04"
sys.path.insert(0, str(PAPER / "analysis"))
import evaluation as ev  # noqa: E402
import store  # noqa: E402

_tables = ev.tables


def complete_tables():
    """evaluation.tables() without the configurations whose R1-vit at K = all is not measured yet (a target still
    running): Evaluation needs it for every configuration it reads"""
    out = _tables()
    a = pd.concat(out)
    ok = set(a[(a.method == "R1-vit") & a.k_all & (a.split == "test")].configuration)
    return [x[x.configuration.isin(ok)] for x in out]


ev.tables = complete_tables
METHOD = re.compile(r"^(control|transfer)-(.+)-from-(.+)$")
KS = ["all", "20", "100"]


def measured(table):
    """the directed pairs (source, target) of the run's measurements"""
    out = set()
    for t, m in table[["configuration", "method"]].drop_duplicates().itertuples(index=False):
        g = METHOD.match(str(m))
        if g:
            out.add((g.group(3), t))
    return sorted(out)


def experiment(source, target, registry):
    """the experiment of the derived configuration of the pair (the target's, else the source's)"""
    e = registry.get(target, "")
    return e if e not in ("", "base") else registry.get(source, "")


def rows(e, pairs, registry, ids):
    out, not_yet = [], []
    for s, t in pairs:
        kinds = [f"{role}-{k}-from-{s}" for role in ("control", "transfer") for k in ev.TUNED]
        opts = [m for m in kinds if (t, m, "test", "all") in e.scores]
        try:
            ref = e.generic(t)
            best = e.choose(t, opts)
        except (AssertionError, ValueError, KeyError) as error:
            not_yet.append({"source": s, "target": t, "reason": repr(error)[:200]})
            continue
        try:
            own = e.own(t)
        except (AssertionError, ValueError, KeyError):
            own = None                              # a derived configuration has no own encoder
        for k in KS:
            if (t, best, "test", k) not in e.scores or (t, ref, "test", k) not in e.scores:
                continue
            err, err_r1 = e.test(t, best, k).mean(), e.test(t, ref, k).mean()
            err_own = e.test(t, own, k).mean() if own and (t, own, "test", k) in e.scores else float("nan")
            out.append(dict(run="norris-04", source_id=ids.get(s, ""), target_id=ids.get(t, ""), source=s, target=t,
                            level=ev.level(t), method=best, chosen_on="selection", n_candidates=len(opts),
                            generic=ref, own=own or "", err=err, err_own=err_own, err_r1=err_r1, r_gen=err / err_r1,
                            r_own=err / err_own, tuned=err / err_r1, vae=float("nan"),
                            derived_by="src/_experimental/_2026_12_18_norris_04/pair_table.py",
                            experiment=experiment(s, t, registry), split=2 if t.endswith("-split2") else 1, k=k))
    return pd.DataFrame(out), pd.DataFrame(not_yet)


def intervals(table):
    """bootstrap.py of Norris 02 on Norris_04: the selected kind against the generic encoder, per pair"""
    comparisons = table[["method", "generic", "target", "level"]].drop_duplicates()
    comparisons.columns = ["method_a", "method_b", "configuration", "level"]
    path = OUT / "pairs" / "comparisons.csv"
    comparisons.to_csv(path, index=False)
    subprocess.run([sys.executable, str(PREV / "bootstrap.py"), str(FLOWS), str(OUT / "pairs"), str(path)],
                   cwd=PREV, check=True)
    b = pd.read_csv(OUT / "pairs" / "bootstrap.csv")
    b["k"] = b["k"].astype(str)
    b = b.rename(columns={"method_a": "method", "configuration": "target", "low": "ci_low", "high": "ci_high"})
    return table.merge(b[["method", "target", "k", "ci_low", "ci_high"]], on=["method", "target", "k"], how="left")


def main():
    (OUT / "pairs").mkdir(parents=True, exist_ok=True)
    new = store.measurements("norris-04") if store.measurement_file("norris-04").exists() else \
        pd.read_csv(OUT / "all_results.csv", low_memory=False)
    configs = store.configs()
    registry = dict(zip(configs.name, configs.experiment))
    ids = dict(zip(configs.name, configs.id))
    e = ev.Evaluation()
    table, not_yet = rows(e, measured(new), registry, ids)
    not_yet.to_csv(OUT / "pairs" / "not_yet.csv", index=False)
    if len(table):
        table = intervals(table)
    old = store.pairs()
    old = old[old.run != "norris-04"]
    pd.concat([old, table], ignore_index=True).to_csv(STORE / "pairs.csv", index=False)
    print(f"pairs.csv: {len(table)} rows of norris-04 ({table.groupby(['source', 'target']).ngroups if len(table) else 0} "
          f"pairs); {len(not_yet)} pairs not yet")


if __name__ == "__main__":
    main()
