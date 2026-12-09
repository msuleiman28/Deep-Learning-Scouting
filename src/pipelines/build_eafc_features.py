"""Build the EA FC link table and player-season features (Plan.md, milestone 2, task M2.8; D26).

Run from the repository root, after ``python -m src.pipelines.build_player_season_features`` and
``python src/data/download_data.py --eafc`` (needs a Kaggle token):

    python -m src.pipelines.build_eafc_features

Writes:
- data/interim/eafc_tm_link.csv: Transfermarkt player_id <-> EA (SoFIFA) id, with score and method.
- data/processed/player_season_eafc.csv: EA features per (player_id, feature_season), for the same
  population as player_season_features.csv (every player-season with >= 450 big-5 league minutes).

Prints the match rate (for the population and for the transfers), the club-agreement audit, every
pass-2 link for eyeballing, and EA coverage per feature season.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.eafc import club_agreement, club_names, load_eafc, main_clubs, match_eafc, season_features
from src.data.transfermarkt import load_tables

ROOT = Path(__file__).resolve().parents[2]
RAW, INTERIM, OUT = ROOT / "data/raw", ROOT / "data/interim", ROOT / "data/processed"


def main() -> pd.DataFrame:
    ea = load_eafc(RAW / "eafc")
    tm = load_tables(RAW / "transfermarkt")
    ps = pd.read_csv(OUT / "player_season_features.csv", usecols=["player_id", "feature_season"])
    t = pd.read_csv(OUT / "transfers_multiseason.csv", usecols=["player_id", "feature_season"])
    mains = main_clubs(tm["games"], tm["appearances"], ps.player_id.unique())
    names = club_names(tm["clubs"], tm["transfers"])

    link = match_eafc(ea, tm["players"], ps.player_id.unique(), mains, names)
    INTERIM.mkdir(parents=True, exist_ok=True)
    link.to_csv(INTERIM / "eafc_tm_link.csv", index=False)
    feats = season_features(ea, link, ps)
    feats.to_csv(OUT / "player_season_eafc.csv", index=False)

    n_pop, n_t = ps.player_id.nunique(), t.player_id.nunique()
    print(f"EA links: {len(link):,} of {n_pop:,} population players ({len(link) / n_pop:.1%});",
          link.method.value_counts().to_dict())
    lt = link[link.player_id.isin(set(t.player_id))]
    print(f"transfer players linked: {len(lt):,} of {n_t:,} ({len(lt) / n_t:.1%});", lt.method.value_counts().to_dict())
    audit = club_agreement(link, ea, mains, names)
    audit.to_csv(INTERIM / "eafc_tm_link_club_agreement.csv")
    print("club agreement audit:"); print(audit.round(3).to_string())
    print("pass-2 links (all, for eyeballing):")
    p2 = link[link.method == "birth_year_name_club"].merge(tm["players"][["player_id", "name", "dob"]], on="player_id")
    p2 = p2.merge(ea.drop_duplicates("ea_player_id", keep="last")[["ea_player_id", "long_name", "dob"]],
                  on="ea_player_id", suffixes=("_tm", "_ea"))
    print(p2[["name", "dob_tm", "long_name", "dob_ea", "score"]].to_string(index=False))
    cov = t.merge(feats, on=["player_id", "feature_season"], how="left")
    print("EA available for transfers, per feature season:",
          cov.groupby("feature_season").ea_available.mean().round(3).to_dict())
    print(f"Saved {INTERIM / 'eafc_tm_link.csv'} and {OUT / 'player_season_eafc.csv'} ({len(feats):,} rows)")
    return feats


if __name__ == "__main__":
    main()
