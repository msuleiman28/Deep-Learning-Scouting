"""Run a COPY of the final notebook and save the variables behind its figures.

The hand-in notebook (handin/final/arab_favela_final.ipynb) is never touched: it is copied to
presentation/build/nb/, next to links to its data/ and checkpoints/, executed there with one extra
cell at the end, and that cell pickles the variables the poster and slide figures are re-plotted
from (same numbers, presentation styling). The runs are deterministic, so the copy prints exactly
the hand-in's numbers.

Run from the repository root:  .venv/bin/python presentation/scripts/export_figure_data.py
"""
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "handin" / "final"
BUILD = ROOT / "presentation" / "build" / "nb"
OUT = ROOT / "presentation" / "build" / "figure_data.pkl"

DUMP_CELL = f'''
import pickle
names = ["data", "size_curve", "SIZES", "models", "baselines", "bar", "fifths", "ev",
         "scout", "top10", "club_name", "p_avg"]
dump = {{n: globals()[n] for n in names if n in globals()}}
missing = [n for n in names if n not in globals()]
with open(r"{OUT}", "wb") as f:
    pickle.dump(dump, f)
print("dumped", sorted(dump), "missing", missing)
'''


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    for name in ["data", "checkpoints"]:
        link = BUILD / name
        if not link.exists():
            link.symlink_to(FINAL / name, target_is_directory=True)
    nb = nbformat.read(FINAL / "arab_favela_final.ipynb", as_version=4)
    nb.cells.append(nbformat.v4.new_code_cell(DUMP_CELL))
    copy = BUILD / "final_copy.ipynb"
    nbformat.write(nb, copy)
    jupyter = ROOT / ".venv" / "bin" / "jupyter"
    subprocess.run([str(jupyter), "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=1200", copy.name], cwd=BUILD, check=True)
    print(f"saved {OUT}")


if __name__ == "__main__":
    sys.exit(main())
