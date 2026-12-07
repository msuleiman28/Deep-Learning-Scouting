"""Zip the milestone 2 hand-in: handin/milestone2.zip (Plan.md, M2.12).

Run from the repository root, after ``python -m src.pipelines.export_milestone2`` and after the
report has been exported to PDF:

    python -m src.pipelines.package_milestone2

The zip holds one folder, ``arab_favela_milestone2/``, with everything needed to read the report and
rerun the notebook without our repository: the executed notebook, the report (PDF), the run logs
and the small CSVs in ``data/`` that the notebook reads, plus a short README.txt.

The zip contains exported data, so it is git-ignored (``handin/*.zip``) and goes only to the course.
The script stops if a file is missing, and warns (without stopping) if the report still has a
placeholder or the PDF is older than the Word file it was exported from.
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HANDIN = ROOT / "handin" / "milestone2"
NAME = "arab_favela_milestone2"
OUT = ROOT / "handin" / "milestone2.zip"

FILES = [f"{NAME}.ipynb", f"{NAME}.pdf", "run_log.csv", "run_log_not_shown.csv", "run_table.csv"]

README = f"""Arab Favela - milestone 2

{NAME}.pdf      the report
{NAME}.ipynb    the executed notebook, in the guide's six sections
run_log.csv              every network run in the notebook: hyperparameters, seeds, results
run_log_not_shown.csv    two further runs mentioned in the report but not shown in the notebook
run_table.csv            all runs in one table (notebook section 4.10)
data/                    the small CSV files the notebook reads (exported from the raw sources)

To rerun: open the notebook from this folder and run all (about 1.5 minutes on a laptop CPU).
It needs numpy, pandas, matplotlib, scikit-learn and PyTorch (all available in Colab), and reads
only the files in data/. Tested with Python 3.12, PyTorch 2.15, scikit-learn 1.9, pandas 3.0.

Code that builds data/ from the raw sources:
https://github.com/msuleiman28/Deep-Learning-Scouting (branch milestone2-data)
"""


def report_warnings() -> list[str]:
    """Return warnings about the report: placeholders left in it, or a PDF older than the .docx."""
    warnings = []
    docx, pdf = HANDIN / f"{NAME}.docx", HANDIN / f"{NAME}.pdf"
    if docx.exists():
        xml = zipfile.ZipFile(docx).read("word/document.xml").decode()
        text = re.sub(r"<[^>]+>", "", xml)
        for placeholder in ("TO BE COMPLETED", "TODO", "TBD"):
            if placeholder in text:
                warnings.append(f"the report still contains '{placeholder}'")
        if pdf.exists() and pdf.stat().st_mtime < docx.stat().st_mtime:
            warnings.append(f"{pdf.name} is older than {docx.name}: export the PDF again")
    return warnings


def main() -> None:
    data_files = sorted((HANDIN / "data").glob("*.csv"))
    missing = [f for f in FILES if not (HANDIN / f).exists()]
    if missing or not data_files:
        sys.exit(f"missing: {missing or 'data/*.csv (run export_milestone2 first)'}")

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(HANDIN / f, f"{NAME}/{f}")
        for f in data_files:
            z.write(f, f"{NAME}/data/{f.name}")
        z.writestr(f"{NAME}/README.txt", README)

    with zipfile.ZipFile(OUT) as z:
        for info in z.infolist():
            print(f"{info.file_size:>10,}  {info.filename}")
    print(f"\nWrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)")
    for w in report_warnings():
        print(f"WARNING: {w}")


if __name__ == "__main__":
    main()
