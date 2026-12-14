"""Export the small datasets the final hand-in notebook reads (Plan.md, F7; D15 pattern).

Run from the repository root:

    python -m src.pipelines.export_final

Builds the scouting example (F5, D34) if it is missing, then runs milestone 2's export
(``export_milestone2.main``) into handin/final/data/: it builds any missing table, runs every leakage
check (now including the scouting example's) and **refuses to export if one fails**. Drops the two
milestone 2 files the final notebook doesn't read (``NOT_READ``) and adds
``scouting_example.csv``: the candidate strikers for the drawn club as pseudo-transfers, with their
model inputs, audit dates and, never used as inputs, what actually happened (``actual_*``).
`python -m src.pipelines.package_final` zips the hand-in.
"""

from __future__ import annotations

import pandas as pd

from src.pipelines import build_scouting_example as bse
from src.pipelines import export_milestone2

HANDIN = bse.ROOT / "handin/final/data"
# milestone 2 files the final notebook no longer reads (D35: leakage demo and milestone 1 role agreement removed)
NOT_READ = ["market_value_one_year_later.csv", "role_m1_agreement.csv"]


def main() -> None:
    if not (bse.OUT / "scouting_example.csv").exists():
        bse.main()
    export_milestone2.main(HANDIN)    # leakage checks first; stops if any fails
    for name in NOT_READ:
        (HANDIN / name).unlink(missing_ok=True)
    pd.read_csv(bse.OUT / "scouting_example.csv").to_csv(HANDIN / "scouting_example.csv", index=False)
    print(f"  {'scouting_example.csv':36s} {(HANDIN / 'scouting_example.csv').stat().st_size / 1e3:6.0f} KB")


if __name__ == "__main__":
    main()
