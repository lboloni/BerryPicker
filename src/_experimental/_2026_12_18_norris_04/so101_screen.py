"""so101_screen.py (PLAN-Norris-2026-12-18-Weekend, section 4.8, step 1): screen the LeRobot datasets of the Hugging
Face hub for the SO-101 community. A dataset is kept if:
- its robot_type (meta/info.json) is so101_follower or so101 (so100_follower or so100 only if fewer than 5 SO-101 pass);
- it has at least 20 episodes;
- it has a third-person camera: a video key without wrist, gripper or hand in its name;
- the names of observation.state are the six joints of so101-side (shoulder_pan.pos ... gripper.pos);
- its licence (the card's) allows research use;
and, added by this run (progress file): it is in LeRobot format v3 (the reader of 2026-12-07 reads v3 only), it is not
a simulation (sim, mujoco, isaac, genesis, maniskill in its name or tags), and it is not the source of so101-side.

Writes <out>/candidates/so101.csv: every dataset looked at, with the reason of its rejection or "pass". The info.json
files are cached in <work>/so101_info/ so that a second run reads only the new ones.

usage: python so101_screen.py"""
import json
import pathlib
import re
import time

import pandas as pd

PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
OUT = PAPER / "results" / "runs" / "norris-04" / "candidates"
CACHE = PAPER / "build" / "norris_04" / "so101_info"
SEARCH = ["so101", "so-101", "so_101", "so100", "so-100"]
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
RESEARCH = {"apache-2.0", "mit", "cc-by-4.0", "cc-by-sa-4.0", "cc0-1.0", "cc-by-nc-4.0", "cc-by-nc-sa-4.0",
            "cc-by-3.0", "odc-by", "odbl", "pddl", "bsd-3-clause", "bsd-2-clause", "openrail", "cc-by-nc-nd-4.0",
            "llama3", "gpl-3.0", "lgpl-3.0", "afl-3.0", "artistic-2.0", "ecl-2.0", "unlicense", "wtfpl"}
SIM = re.compile(r"sim|mujoco|isaac|genesis|maniskill|gym", re.I)
WRIST = re.compile(r"wrist|gripper|hand", re.I)
OWN_SOURCE = "lerobot/svla_so101_pickplace"


def licence(info):
    tags = [t[8:] for t in (info.tags or []) if t.startswith("license:")]
    return tags[0] if tags else ""


def info_json(repo):
    path = CACHE / (repo.replace("/", "__") + ".json")
    if path.exists():
        return json.loads(path.read_text()) if path.stat().st_size else None
    from huggingface_hub import hf_hub_download
    try:
        f = hf_hub_download(repo, "meta/info.json", repo_type="dataset")
        text = pathlib.Path(f).read_text()
    except Exception:
        text = ""
    path.write_text(text)
    time.sleep(0.2)
    return json.loads(text) if text else None


def state_names(info):
    names = info["features"].get("observation.state", {}).get("names")
    if isinstance(names, dict):
        names = next(iter(names.values())) if len(names) == 1 else None
    return [n[:-4] if str(n).endswith(".pos") else n for n in (names or [])]


def judge(repo, tags, lic, info):
    """the reason a dataset is rejected, or "pass"; and whether it is an SO-100"""
    if repo == OWN_SOURCE:
        return "the source of so101-side", False
    if SIM.search(repo) or any(SIM.search(t) for t in tags):
        return "a simulation", False
    if info is None:
        return "no meta/info.json", False
    so100 = str(info.get("robot_type", "")) in ("so100_follower", "so100")
    if str(info.get("robot_type", "")) not in ("so101_follower", "so101") and not so100:
        return f"robot_type {info.get('robot_type')}", False
    if not str(info.get("codebase_version", "")).startswith("v3"):
        return f"format {info.get('codebase_version')}", so100
    if int(info.get("total_episodes", 0)) < 20:
        return f"{info.get('total_episodes')} episodes", so100
    cams = [k for k, f in info["features"].items() if f.get("dtype") == "video"]
    if not [c for c in cams if not WRIST.search(c)]:
        return f"no third-person camera ({', '.join(cams) or 'none'})", so100
    if state_names(info) != JOINTS:
        return f"state names {state_names(info)}", so100
    if lic.lower() not in RESEARCH:
        return f"licence '{lic or 'none'}'", so100
    return "pass", so100


def main():
    from huggingface_hub import HfApi
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    api, seen = HfApi(), {}
    for q in SEARCH:
        for d in api.list_datasets(search=q, limit=5000, full=True):
            seen[d.id] = d
    rows = []
    for repo, d in sorted(seen.items()):
        tags = list(d.tags or [])
        quick = judge(repo, tags, licence(d), {"features": {}}) if (repo == OWN_SOURCE or SIM.search(repo)) else None
        info = None if quick else info_json(repo)
        reason, so100 = quick or judge(repo, tags, licence(d), info)
        cams = [k for k, f in (info or {}).get("features", {}).items() if f.get("dtype") == "video"]
        rows.append(dict(repo=repo, licence=licence(d), robot_type=(info or {}).get("robot_type", ""),
                         format=(info or {}).get("codebase_version", ""), episodes=(info or {}).get("total_episodes", ""),
                         frames=(info or {}).get("total_frames", ""), fps=(info or {}).get("fps", ""),
                         cameras="|".join(cams), so100=so100, downloads=getattr(d, "downloads", ""), result=reason))
    t = pd.DataFrame(rows)
    n101 = int(((t.result == "pass") & ~t.so100).sum())
    if n101 >= 5:
        t.loc[(t.result == "pass") & t.so100, "result"] = "an SO-100 (5 or more SO-101 pass)"
    t.to_csv(OUT / "so101.csv", index=False)
    print(f"{len(t)} datasets; pass: {int((t.result == 'pass').sum())} (SO-101: {n101})")
    print(t.result.str.split(" ").str[0].value_counts().head(12).to_string())


if __name__ == "__main__":
    main()
