"""The journal of the night on Norris and the morning report rendered from it
(PLAN-Norris.md, "The morning report").

The journal is ``night_journal.yaml`` in the flow directory: a list of steps,
each with step, start, end, status (ok, failed, fixed and rerun, skipped),
note and links. The report ``NIGHT-REPORT-2026-12-08.md`` is rendered after
every step from the journal and from the parts that the night writes by hand
next to it:
- ``report_verdict.md``: the verdict, written at the end (B9);
- ``report_section0.md``: the probe of Part A;
- ``report_results.md``: the results of B6-B8, with the success marks.
A missing part is shown as not written yet.

    python night_journal.py <flow_dir> <step> <status> "<note>" [--start HH:MM] [--links a b ...]
"""

import argparse
import datetime
import pathlib

import yaml

JOURNAL = "night_journal.yaml"
REPORT = "NIGHT-REPORT-2026-12-08.md"
STATUSES = ("ok", "failed", "fixed and rerun", "skipped")


def read(flow_dir):
    path = pathlib.Path(flow_dir, JOURNAL)
    return (yaml.safe_load(open(path)) or []) if path.exists() else []


def append(flow_dir, step, status, note, start=None, links=None, end=None):
    """Append one step to the journal and render the report"""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    entry = {"step": step, "end": end or datetime.datetime.now().isoformat(timespec="seconds"),
             "status": status, "note": note}
    if start:
        entry["start"] = start
    if links:
        entry["links"] = list(links)
    with open(pathlib.Path(flow_dir, JOURNAL), "a") as f:
        yaml.safe_dump([entry], f, sort_keys=False, allow_unicode=True)
    return render(flow_dir)


def _time(value):
    """An ISO time, or HH:MM of the night (before noon: 2026-12-08)"""
    value = str(value)
    if len(value) <= 5:
        day = "2026-12-08" if int(value.split(":")[0]) < 12 else "2026-12-07"
        value = f"{day}T{value}"
    return datetime.datetime.fromisoformat(value).replace(tzinfo=None)


def duration(entry):
    if "start" not in entry:
        return ""
    minutes = (_time(entry["end"]) - _time(entry["start"])).total_seconds() / 60
    return f"{minutes:.0f} min"


def part(flow_dir, name, missing):
    path = pathlib.Path(flow_dir, name)
    return path.read_text().strip() if path.exists() else f"*{missing}*"


def render(flow_dir):
    """Write the report from the journal and the parts; returns its path"""
    entries = read(flow_dir)
    lines = ["# Night report 2026-12-08: the ProprioTransfer runs on Norris", "",
             f"*Rendered {datetime.datetime.now():%Y-%m-%d %H:%M} from `{JOURNAL}`.*", "",
             "## The verdict", "", part(flow_dir, "report_verdict.md", "Written at the end of the night (B9)."), "",
             "## 0. The probe (Part A)", "", part(flow_dir, "report_section0.md", "Not written yet."), "",
             "## The results", "", part(flow_dir, "report_results.md", "Not written yet."), "",
             "## The steps", "", "| End | Duration | Step | Status | Note |", "|---|---|---|---|---|"]
    for e in entries:
        note = str(e.get("note", "")).replace("|", "/").replace("\n", " ")
        lines.append(f"| {_time(e['end']):%H:%M} | {duration(e)} | {e['step']} | {e['status']} | {note} |")
    lines += ["", "## The links", ""]
    for e in entries:
        for link in e.get("links", []):
            lines.append(f"- {e['step']}: `{link}`")
    problems = [e for e in entries if e["status"] in ("failed", "skipped")]
    lines += ["", "## Open problems", ""]
    lines += [f"- **{e['step']}** ({e['status']}): {e.get('note', '')}" for e in problems] or ["None so far."]
    path = pathlib.Path(flow_dir, REPORT)
    path.write_text("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("flow_dir")
    parser.add_argument("step")
    parser.add_argument("status", choices=STATUSES)
    parser.add_argument("note")
    parser.add_argument("--start")
    parser.add_argument("--links", nargs="*")
    args = parser.parse_args()
    print(append(args.flow_dir, args.step, args.status, args.note, start=args.start, links=args.links))
