"""Put the graphs and tables of the flow into the report.

The report has a place for each result, between <!-- result: name --> and <!-- end -->. Only the
text between these two comments is replaced; a result which does not exist stays as it is.
"""

import pathlib
import re
import shutil

import yaml


def fill_report(text, blocks):
    """blocks: name of the result -> the new text of its place."""
    for name, block in blocks.items():
        pattern = re.compile(rf"(<!-- result: {re.escape(name)} -->\n).*?(\n<!-- end -->)", re.DOTALL)
        text, count = pattern.subn(lambda match: match[1] + block + match[2], text)
        if count != 1:
            raise ValueError(f"The report has {count} places for the result {name}")
    return text


def update_state(text, state):
    """state: beginning of the name of the experiment -> its new state, in the table at the start."""
    lines = text.split("\n")
    for name, value in state.items():
        row, = [k for k, line in enumerate(lines) if line.startswith(f"| {name}")]
        lines[row] = f"| {lines[row].split(' | ')[0][2:]} | {value} |"
    return "\n".join(lines)


def figure_number(text, name):
    """The label of the result in the report, for example Figure 4."""
    place = re.search(rf"<!-- result: {re.escape(name)} -->\n(.*?)\n<!-- end -->", text, re.DOTALL)[1]
    return re.search(r"(?:Figure|Table) [A-Z]?\d+", place)[0]


def make_block(entry, number, figures="figures"):
    """The Markdown of one result: its images, or its table, and the caption. figures: the directory of the
    figures, next to the report."""
    caption = f"*{number}: {entry['caption']} {entry['source']}.*"
    if "table" in entry:
        return f"{entry['table'].strip()}\n\n{caption}"
    images = "\n\n".join(f"![{number}]({figures}/{name}.png)" for name in entry["files"])
    links = ", ".join(f"[{name}.pdf]({figures}/{name}.pdf)" for name in entry["files"])
    return f"{images}\n\n{caption} PDF: {links}"


def write_report(results_file, report, figures="figures"):
    """results_file: results.yaml of the stage Compare, next to its figures; report: the file of the report;
    figures: the directory of its figures, next to it."""
    results_file, report = pathlib.Path(results_file), pathlib.Path(report)
    results = yaml.safe_load(results_file.read_text())
    text = report.read_text()
    blocks = {name: make_block(entry, figure_number(text, name), figures) for name, entry in results["results"].items()}
    (report.parent / figures).mkdir(exist_ok=True)
    for entry in results["results"].values():
        for name in entry.get("files", []):
            for extension in ("pdf", "png"):
                target = report.parent / figures / f"{name}.{extension}"
                shutil.copy2(results_file.parent / f"{name}.{extension}", f"{target}.part")
                pathlib.Path(f"{target}.part").replace(target)  # nobody reads half a file
    part = report.with_name(report.name + ".part")
    part.write_text(update_state(fill_report(text, blocks), results["state"]))
    part.replace(report)
    return list(blocks)
