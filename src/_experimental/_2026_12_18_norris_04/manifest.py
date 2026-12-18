"""manifest.py (PLAN-Norris-2026-12-18-Weekend, section 7.2): <out>/MANIFEST.md, where every kind of data of the run
lies (git or a Norris path) and its size; written at every checkpoint. A size on the network disk that takes longer
than LIMIT seconds to count is given as "not counted".

usage: python manifest.py"""
import datetime
import pathlib
import subprocess

PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
OUT = PAPER / "results" / "runs" / "norris-04"
NORRIS = [("the workspace: encoders, latents, the per-frame predictions (`predictions.pt`), executed notebooks",
           pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows/Norris_04")),
          ("the driver's work folder: units, ledger, logs, pids, CPU-track marks", PAPER / "build" / "norris_04"),
          ("the packs (every new pack of this run, and the earlier ones)",
           pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerriPicker_Demopacks/ProprioTransfer")),
          ("the downloaded sources (DREAM)",
           pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/ProprioTransfer-Explore/data/dream")),
          ("the downloaded sources (LeRobot)", pathlib.Path.home() / "lerobot_import04")]
LIMIT = 600


def size(path):
    if not path.exists():
        return "absent"
    try:
        out = subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True, timeout=LIMIT).stdout
        return out.split()[0] if out else "not counted"
    except subprocess.TimeoutExpired:
        return "not counted"


def git_rows():
    rows = []
    for d in sorted(p for p in OUT.iterdir() if p.is_dir()) if OUT.exists() else []:
        files = [f for f in d.rglob("*") if f.is_file()]
        total = sum(f.stat().st_size for f in files)
        rows.append((f"`{d.relative_to(PAPER)}/`", len(files), f"{total / 1e6:.1f} MB"))
    for f in sorted(p for p in OUT.iterdir() if p.is_file()) if OUT.exists() else []:
        rows.append((f"`{f.relative_to(PAPER)}`", 1, f"{f.stat().st_size / 1e6:.1f} MB"))
    return rows


def main():
    lines = ["# MANIFEST of the run Norris 04", "",
             f"Written by `manifest.py` (PLAN-Norris-2026-12-18-Weekend, 7.2) at "
             f"{datetime.datetime.now().isoformat(timespec='minutes')}. Nothing on Norris is deleted.", "",
             "## In git (the paper repository)", "", "| Path | Files | Size |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in git_rows()]
    lines += ["| `results/store/` (registry rows, pair rows, `measurements/norris-04.csv.gz`) | – | – |", "",
              "## On Norris", "", "| What | Path | Size |", "|---|---|---|"]
    lines += [f"| {what} | `{path}` | {size(path)} |" for what, path in NORRIS]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "MANIFEST.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
