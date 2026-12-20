"""make_a10.py (PLAN-Norris-2026-12-18-Weekend, section 4.3, tiers A10 and B8): the source-side packs: the technique
chosen by select_a10.py applied to the source frames, toward the target (techniques.make(source, technique, target),
the pack <source>-t-<technique>-for-<target>), registered as E5. `seg` needs the segmented pack of the configuration
it is applied to: where the source has none, the next technique of the ranking is taken (written into the choice).

usage: python make_a10.py <A10 | B8>   (A10: the best technique of each pair; B8: the second, for pairs 1-12, and the best two
                                        for pairs 13-14 once select_a10.py b2 has run)"""
import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import register  # noqa: E402
import techniques  # noqa: E402
from select_a10 import OUT  # noqa: E402

CHOICE = OUT / "techniques" / "a10_choice.yaml"
CHOICE_13_14 = OUT / "techniques" / "b8_choice_13_14.yaml"


def applicable(source, ranked):
    return [t for t in ranked if t != "seg" or techniques.segmented_pack(source) is not None]


def source_packs(tier, choice=None, choice_13_14=None):
    """[(pair number, source, target, technique, kind, pack name)] of the tier; B8 also takes the best two techniques
    of pairs 13-14 (b8_choice_13_14.yaml, written after the B2 checkpoint)"""
    choice = choice or yaml.safe_load(open(CHOICE))
    out = []
    for i, c in choice.items():
        ranked = applicable(c["source"], sorted(c["gains"], key=c["gains"].get, reverse=True))
        k = 0 if tier == "A10" else 1
        if len(ranked) > k:
            tech = ranked[k]
            out.append((int(i), c["source"], c["target"], tech, c["kind"], techniques.name(c["source"], tech, c["target"])))
    if tier == "B8" and choice_13_14 is None and CHOICE_13_14.exists():
        choice_13_14 = yaml.safe_load(open(CHOICE_13_14))
    for i, c in (choice_13_14 or {}).items() if tier == "B8" else []:
        ranked = applicable(c["source"], sorted(c["gains"], key=c["gains"].get, reverse=True))
        for tech in ranked[:2]:
            out.append((int(i), c["source"], c["target"], tech, c["kind"], techniques.name(c["source"], tech, c["target"])))
    return out


def main(tier):
    for i, s, t, tech, kind, n in source_packs(tier):
        techniques.make(s, tech, t)
        register.register(n, s, "E5", tech, "", notes=f"{tier}: at the source, toward {t} (pair {i})")
        print(tier, i, n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
