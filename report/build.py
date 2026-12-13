#!/usr/bin/env python3
"""Builds report/report.pdf.

  python report/build.py

1. Collects everything the report shows from the repository into report/generated/data.json:
   capture checks (summary.json), each experiment's results/<exp>/stats.json and figures,
   the final panoramas, report/log.md (or LOG.md) and AI_USE.md. The report reads numbers only from this file,
   so every number in it comes from the submitted statistics.
2. Compiles report/report.typ with Typst.
3. Prints the page count (limit: 10) and the number of TODO boxes left.
"""
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
OUT = REPORT / "generated" / "data.json"
EXPERIMENTS = ["E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]
FIG_EXT = {".png", ".jpg", ".jpeg", ".svg"}
PAGE_LIMIT = 10

sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402


def rel(p: Path) -> str:
    """Path as Typst sees it with --root at the repository: /results/E2/fig.png."""
    return "/" + p.relative_to(ROOT).as_posix()


def read_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def parse_log(text: str) -> list[dict]:
    """LOG.md: '## <date>' headings followed by '- ' items (continuation lines are indented)."""
    days, cur = [], None
    for line in text.splitlines():
        if line.startswith("## "):
            cur = {"date": line[3:].strip(), "items": []}
            days.append(cur)
        elif cur is not None and line.startswith("- "):
            cur["items"].append(line[2:].strip())
        elif cur is not None and cur["items"] and line.startswith("  ") and line.strip():
            cur["items"][-1] += " " + line.strip()
    return days


def parse_md_table(text: str) -> list[list[str]]:
    """Rows of the first Markdown table (header and separator excluded)."""
    rows = [l for l in text.splitlines() if l.strip().startswith("|")]
    body = [r for r in rows[1:] if not re.fullmatch(r"\|[\s:|-]*\|", r.strip())]
    return [[c.strip() for c in r.strip().strip("|").split("|")] for r in body]


def segments(text: str) -> list[dict]:
    """Splits `code` spans out of a Markdown string so that Typst can set them in monospace."""
    parts = re.split(r"`([^`]*)`", text)
    return [{"code": i % 2 == 1, "text": p} for i, p in enumerate(parts) if p]


def collect() -> dict:
    exps = {}
    for e in EXPERIMENTS:
        d = config.RESULTS / e
        figs = sorted(rel(f) for f in d.glob("*") if f.suffix.lower() in FIG_EXT) if d.exists() else []
        exps[e] = {"stats": read_json(d / "stats.json"), "figures": figs}
    pano = {}
    for s in (1, 2):
        f = config.RESULTS / "panorama" / f"set{s}.jpg"
        pano[f"set{s}"] = {"image": rel(f) if f.exists() else None,
                           "stats": read_json(config.RESULTS / "panorama" / f"set{s}_stats.json")}
    # the report shows the condensed log (report/log.md) when it exists; LOG.md keeps everything
    log_file = next((f for f in (ROOT / "report" / "log.md", ROOT / "LOG.md") if f.exists()), None)
    log = parse_log(log_file.read_text()) if log_file else []
    log = [{"date": d["date"], "items": [segments(i) for i in d["items"]]} for d in log]
    ai = parse_md_table((ROOT / "AI_USE.md").read_text()) if (ROOT / "AI_USE.md").exists() else []
    return {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "capture": {"set1": read_json(config.frames_dir(1) / "summary.json"),
                    "set2": read_json(config.frames_dir(2) / "summary.json")},
        "experiments": exps,
        "panorama": pano,
        "log": log,
        "ai_use": [dict(zip(["date", "tool", "asked", "kept", "error"], [segments(c) for c in r])) for r in ai],
    }


def typst_eval(expr: str):
    r = subprocess.run(["typst", "eval", expr, "--in", str(REPORT / "report.typ"), "--root", str(ROOT)],
                       capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(collect(), ensure_ascii=False, indent=1))
    pdf = REPORT / "report.pdf"
    r = subprocess.run(["typst", "compile", "--root", str(ROOT), str(REPORT / "report.typ"), str(pdf)])
    if r.returncode:
        sys.exit(r.returncode)
    pages = typst_eval("query(<total-pages>).first().value")
    todos = typst_eval("query(<todo>).len()")
    print(f"{pdf.relative_to(ROOT)}: {pages} pages (limit {PAGE_LIMIT}), {todos} TODO boxes left")
    if pages and pages > PAGE_LIMIT:
        print(f"WARNING: {pages - PAGE_LIMIT} page(s) over the limit")


if __name__ == "__main__":
    main()
