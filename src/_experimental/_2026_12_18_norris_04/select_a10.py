"""select_a10.py (PLAN-Norris-2026-12-18-Weekend, section 4.3, tiers A10 and B8): for each of pairs 1-12, the
techniques of tier A4 ranked by their gain on the validation split (split `selection`, never `test`): the error of the
pair (Norris 03, source -> target) minus the error with the technique applied to the target (Norris 04, source ->
<target>-t-<tech>-for-<source>), both with the pair's selected kind, mlp, every k, the mean over the joints and seeds.
The best technique is A10's, the second B8's; a technique without a measurement is left out of the ranking.

Writes <out>/techniques/a10_choice.yaml and .md, appends the table to the progress file (section 4.3: the choice is
written there before A10 starts) and writes <work>/RELOAD, so that the driver adds the A10 units.

usage: python select_a10.py        (pairs 1-12, before A10)
       python select_a10.py b2     (pairs 13-14, after the B2 checkpoint: the best two go to B8)"""
import pathlib
import re
import sys

import pandas as pd
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import techniques  # noqa: E402

PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
OUT = PAPER / "results" / "runs" / "norris-04"
WORK = PAPER / "build" / "norris_04"
PROGRESS = PAPER / "design" / "PROGRESS-Norris-2026-12-18-Weekend.md"


def pair_error(d, source, target, kind):
    pattern = re.compile(rf"^(control|transfer)-{re.escape(kind)}-from-{re.escape(source)}$")
    rows = d[(d.configuration == target) & (d.split == "selection") & (d.regressor == "mlp")
             & d.method.astype(str).str.match(pattern)]
    return float(rows.rmse.mean()) if len(rows) else None


def choose(old, new):
    """{pair number: {source, target, kind, baseline, gains {tech: gain}, best, second}}"""
    out = {}
    for i, (s, t, kind) in enumerate(techniques.PAIRS, 1):
        base = pair_error(old, s, t, kind)
        gains = {}
        for s2, t2, tech, _ in techniques.a4_packs():
            if (s2, t2) == (s, t):
                e = pair_error(new, s, techniques.name(t, tech, s), kind)
                if e is not None and base is not None:
                    gains[tech] = round(base - e, 5)
        ranked = sorted(gains, key=gains.get, reverse=True)
        out[i] = {"source": s, "target": t, "kind": kind, "baseline": base, "gains": gains,
                  "best": ranked[0] if ranked else None, "second": ranked[1] if len(ranked) > 1 else None}
    return out


def choose_b2(new):
    """pairs 13-14 (section 6.2, B8: "the best two on pairs 13-14"): Norris 03 has no kind and no error for them, so
    the baseline is their pair in this run (A6, the kind the store chose) and the gains are those of the 7 techniques
    of B2, both from Norris 04, split `selection`"""
    out = {}
    for i, (s, t, kind) in enumerate(techniques.PAIRS_B2, len(techniques.PAIRS) + 1):
        base = pair_error(new, s, t, kind)
        gains = {}
        for s2, t2, tech, _ in techniques.b2_packs():
            if (s2, t2) == (s, t):
                e = pair_error(new, s, techniques.name(t, tech, s), kind)
                if e is not None and base is not None:
                    gains[tech] = round(base - e, 5)
        ranked = sorted(gains, key=gains.get, reverse=True)
        out[i] = {"source": s, "target": t, "kind": kind, "baseline": base, "gains": gains,
                  "best": ranked[0] if ranked else None, "second": ranked[1] if len(ranked) > 1 else None}
    return out


def table(choice):
    lines = ["| # | Source → target | kind | baseline (selection) | gains | A10 | B8 |", "|---|---|---|---|---|---|---|"]
    for i, c in choice.items():
        gains = ", ".join(f"{k} {v:+.4f}" for k, v in c["gains"].items()) or "none measured"
        base = f"{c['baseline']:.4f}" if c["baseline"] is not None else "–"
        lines.append(f"| {i} | `{c['source']}` → `{c['target']}` | {c['kind']} | {base} | {gains} | "
                     f"{c['best'] or '–'} | {c['second'] or '–'} |")
    return lines


def main():
    old = pd.read_csv(PAPER / "results" / "runs" / "norris-03" / "all_results.csv", low_memory=False)
    new = pd.read_csv(OUT / "all_results.csv", low_memory=False)
    choice = choose(old, new)
    (OUT / "techniques").mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(choice, open(OUT / "techniques" / "a10_choice.yaml", "w"), sort_keys=False)
    text = ["", "### The technique of tiers A10 and B8 (section 4.3), chosen on the validation split", "",
            "The gain is the error of the pair minus the error with the technique applied to the target (split "
            "`selection`, mlp, the mean over joints, k and seeds). Written by `select_a10.py` before A10 starts.", ""]
    text += table(choice)
    (OUT / "techniques" / "a10_choice.md").write_text("\n".join(text) + "\n")
    with open(PROGRESS, "a") as f:
        f.write("\n".join(text) + "\n")
    (WORK / "RELOAD").touch()
    print("\n".join(text))


def main_b2():
    new = pd.read_csv(OUT / "all_results.csv", low_memory=False)
    choice = choose_b2(new)
    yaml.safe_dump(choice, open(OUT / "techniques" / "b8_choice_13_14.yaml", "w"), sort_keys=False)
    text = ["", "### The techniques of tier B8 for pairs 13-14 (section 6.2), chosen on the validation split", "",
            "As for pairs 1-12, but the baseline and the gains are both of this run (A6 and B2): the best two "
            "techniques go to B8 (the columns A10 and B8 below are the first and second). Written by "
            "`select_a10.py b2` after the B2 checkpoint.", ""]
    text += table(choice)
    (OUT / "techniques" / "b8_choice_13_14.md").write_text("\n".join(text) + "\n")
    with open(PROGRESS, "a") as f:
        f.write("\n".join(text) + "\n")
    (WORK / "RELOAD").touch()
    print("\n".join(text))


if __name__ == "__main__":
    main_b2() if sys.argv[1:] == ["b2"] else main()
