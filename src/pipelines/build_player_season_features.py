"""Build data/processed/player_season_features.csv (Plan.md, milestone 2, task M2.3).

Run from the repository root, after ``python -m src.pipelines.build_transfers_multiseason``:

    python -m src.pipelines.build_player_season_features

Population: every player-season with >= MIN_FEATURE_MINUTES big-5 league minutes in a feature season
(the transfer funnel's rule, D13), not only players who moved, so the same table can later score
candidate players for the ranking. Column definitions and time windows are in
``src/features/player_season.py``; for players who moved, the features only count games before
their transfer date (D20), which needs ``transfers_multiseason.csv``.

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


def transfer_cutoffs(transfers_path: Path) -> pd.DataFrame:
    """(player_id, feature_season, cutoff = transfer date) for every transfer (D20)."""
    t = pd.read_csv(transfers_path, usecols=["player_id", "feature_season", "transfer_date"],
                    parse_dates=["transfer_date"])
    return t.rename(columns={"transfer_date": "cutoff"})


def build(tm: dict[str, pd.DataFrame], cutoffs: pd.DataFrame) -> pd.DataFrame:
    """Player-season features for the big-5 population of every feature season.

    The population (>= MIN_FEATURE_MINUTES big-5 minutes over the whole season) is the funnel's
    rule and is not cut; the feature columns are cut at the transfer date (D20).
    """
    b5 = big5_minutes(tm["games"], tm["appearances"])
    b5 = (b5[b5.season.isin(FEATURE_SEASONS)].groupby(["player_id", "season"]).minutes.sum()
          .rename("big5_minutes").reset_index().rename(columns={"season": "feature_season"}))
    pop = b5[b5.big5_minutes >= MIN_FEATURE_MINUTES]
    feats = player_season_features(league_season_totals(tm["games"], tm["appearances"], FEATURE_SEASONS,
                                                        cutoffs))
    out = pop.merge(feats, on=KEY, how="left", validate="one_to_one")
    return (out[KEY + ["big5_minutes"] + FEATURE_COLUMNS + ["fs_last_game_date"]]
            .sort_values(KEY).reset_index(drop=True))


def check(features: pd.DataFrame, transfers_path: Path) -> None:
    print(features.groupby("feature_season").size().rename("player-seasons").to_string())
    missing = features[FEATURE_COLUMNS].isna().sum()
    print("missing values:", "none" if missing.sum() == 0 else missing[missing > 0].to_dict())
    if transfers_path.exists():
        t = pd.read_csv(transfers_path, usecols=KEY)
        found = t.merge(features[KEY], on=KEY, how="left", indicator=True)._merge.eq("both")
        print(f"transfers with a player-season row: {found.sum():,} / {len(t):,}")


def main(out_dir: Path = OUT) -> pd.DataFrame:
    transfers_path = out_dir / "transfers_multiseason.csv"
    if not transfers_path.exists():
        raise FileNotFoundError(f"{transfers_path} not found: run "
                                "python -m src.pipelines.build_transfers_multiseason first")
    tm = load_tables(RAW / "transfermarkt")
    features = build(tm, transfer_cutoffs(transfers_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(out_dir / "player_season_features.csv", index=False)
    print(f"Saved {len(features):,} player-seasons to {out_dir / 'player_season_features.csv'}")
    check(features, transfers_path)
    return features


if __name__ == "__main__":
    main()
