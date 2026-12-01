"""Build data/processed/player_season_features.csv (Plan.md, milestone 2, task M2.3).

Run from the repository root, after ``python -m src.pipelines.build_transfers_multiseason``:

    python -m src.pipelines.build_player_season_features

Population: every player-season with >= MIN_FEATURE_MINUTES big-5 league minutes in a feature season
(the transfer funnel's rule, D13), not only players who moved, so the same table can later score
candidate players for the ranking. Column definitions and time windows are in
``src/features/player_season.py``.

Checks printed at the end: rows per season, missing values, and that every transfer in
``transfers_multiseason.csv`` finds its player-season row.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.transfermarkt import load_tables
from src.features.player_season import FEATURE_COLUMNS, league_season_totals, player_season_features
from src.pipelines.build_transfers_multiseason import FEATURE_SEASONS, MIN_FEATURE_MINUTES, big5_minutes

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
KEY = ["player_id", "feature_season"]


def build(tm: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Player-season features for the big-5 population of every feature season."""
    b5 = big5_minutes(tm["games"], tm["appearances"])
    b5 = (b5[b5.season.isin(FEATURE_SEASONS)].groupby(["player_id", "season"]).minutes.sum()
          .rename("big5_minutes").reset_index().rename(columns={"season": "feature_season"}))
    pop = b5[b5.big5_minutes >= MIN_FEATURE_MINUTES]
    feats = player_season_features(league_season_totals(tm["games"], tm["appearances"], FEATURE_SEASONS))
    out = pop.merge(feats, on=KEY, how="left", validate="one_to_one")
    return out[KEY + ["big5_minutes"] + FEATURE_COLUMNS].sort_values(KEY).reset_index(drop=True)


def check(features: pd.DataFrame, transfers_path: Path) -> None:
    print(features.groupby("feature_season").size().rename("player-seasons").to_string())
    missing = features[FEATURE_COLUMNS].isna().sum()
    print("missing values:", "none" if missing.sum() == 0 else missing[missing > 0].to_dict())
    if transfers_path.exists():
        t = pd.read_csv(transfers_path, usecols=KEY)
        found = t.merge(features[KEY], on=KEY, how="left", indicator=True)._merge.eq("both")
        print(f"transfers with a player-season row: {found.sum():,} / {len(t):,}")


def main(out_dir: Path = OUT) -> pd.DataFrame:
    tm = load_tables(RAW / "transfermarkt")
    features = build(tm)
    out_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(out_dir / "player_season_features.csv", index=False)
    print(f"Saved {len(features):,} player-seasons to {out_dir / 'player_season_features.csv'}")
    check(features, out_dir / "transfers_multiseason.csv")
    return features


if __name__ == "__main__":
    main()
