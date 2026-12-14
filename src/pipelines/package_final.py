"""Zip the final hand-in: handin/final.zip (Plan.md, F7).

Run from the repository root, after ``python -m src.pipelines.export_final`` and after running the
notebook top to bottom (it writes the run logs and the checkpoint):

    python -m src.pipelines.package_final

The zip holds one folder, ``arab_favela_final/``, with everything needed to rerun the notebook without
our repository: the executed notebook, the final model's checkpoint, the run logs and the small CSVs
in ``data/``, plus a short README.txt. It contains exported data, so it is git-ignored
(``handin/*.zip``) and goes only to the course. The script stops if a file is missing.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HANDIN = ROOT / "handin" / "final"
NAME = "arab_favela_final"
OUT = ROOT / "handin" / "final.zip"

FILES = [f"{NAME}.ipynb", "checkpoints/n_club_final.pt", "run_log.csv", "run_log_not_shown.csv", "run_table.csv"]

README = f"""Arab Favela - final submission

{NAME}.ipynb      the executed notebook
checkpoints/n_club_final.pt   the final model (N-club, 5 seeds): network weights per seed and the input list
run_log.csv                   every network run in the notebook: hyperparameters, seeds, results
run_log_not_shown.csv         two further runs (milestone 2) mentioned but not shown in the notebook
run_table.csv                 all runs in one table (notebook section 4.10)
data/                         the small CSV files the notebook reads (exported from the raw sources)

To rerun: open the notebook from this folder and run all (about 2 minutes on a laptop CPU). It
loads the checkpoint if present and retrains the final model otherwise (the result is identical).
It needs numpy, pandas, matplotlib, scikit-learn and PyTorch (all available in Colab), and reads
only the files in data/. Tested with Python 3.12, PyTorch 2.15, scikit-learn 1.9, pandas 3.0.

Code that builds data/ from the raw sources:
https://github.com/msuleiman28/Deep-Learning-Scouting (branch final-submission)
"""


def main() -> None:
    data_files = sorted((HANDIN / "data").glob("*.csv"))
    missing = [f for f in FILES if not (HANDIN / f).exists()]
    if missing or not data_files:
        sys.exit(f"missing: {missing or 'data/*.csv (run export_final first)'}")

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


if __name__ == "__main__":
    main()
