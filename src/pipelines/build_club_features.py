"""Build data/processed/transfer_club_features.csv (Plan.md, milestone 2, task M2.9).

Run from the repository root, after ``python -m src.pipelines.build_transfers_multiseason``:

    python -m src.pipelines.build_club_features

Also writes data/interim/club_elo_link_multiseason.csv: every selling and destination club linked to
its ClubElo name, with the match score and method (fuzzy, override, rejected, no_country), for
auditing. Column definitions and time windows are in ``src/features/club_features.py``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.transfermarkt import load_tables
from src.features.club_context import load_elo, match_clubs_to_elo
from src.features.club_features import FEATURE_COLUMNS, KEY, club_features

ROOT = Path(__file__).resolve().parents[2]
RAW, INTERIM, OUT = ROOT / "data/raw", ROOT / "data/interim", ROOT / "data/processed"
ELO_ACTIVE = ("2015-01-01", "2024-06-30")   # ClubElo clubs rated during the multi-season windows


def main() -> pd.DataFrame:
    t = pd.read_csv(OUT / "transfers_multiseason.csv", parse_dates=["transfer_date"])
    tm = load_tables(RAW / "transfermarkt")
    elo = load_elo(RAW / "clubelo/EloRatings.csv")
    clubs = pd.unique(pd.concat([t.from_club_id, t.to_club_id]).dropna())
    link = match_clubs_to_elo(clubs, tm["clubs"], tm["transfers"], elo, ELO_ACTIVE)
    INTERIM.mkdir(parents=True, exist_ok=True)
    link.to_csv(INTERIM / "club_elo_link_multiseason.csv", index=False)

    out = club_features(t, tm, elo, link)
    assert len(out) == len(t) and not out.duplicated(KEY).any()
    out.to_csv(OUT / "transfer_club_features.csv", index=False)

    print("Elo link:", link.method.value_counts().to_dict())
    print(f"Saved {len(out):,} transfers to {OUT / 'transfer_club_features.csv'}")
    print("coverage:", {c: f"{out[c].notna().mean():.1%}" for c in FEATURE_COLUMNS})
    print(out[FEATURE_COLUMNS].describe().T[["mean", "50%", "min", "max"]].round(3).to_string())
    return out


if __name__ == "__main__":
    main()
