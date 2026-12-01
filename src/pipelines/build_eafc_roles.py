"""Build EA FC player roles and role-level competition features (Plan.md, milestone 2; D29; E6).

Run from the repository root, after ``build_transfers_multiseason``, ``build_eafc_features`` and
``python src/data/download_data.py --eafc``:

    python -m src.pipelines.build_eafc_roles            # roles + features (~1 min)
    python -m src.pipelines.build_eafc_roles --k-table  # also the k-selection table (~5 min)

Writes:
- data/interim/eafc_tm_link_extended.csv: the M2.8 link plus destination-squad regulars (pass 1).
- data/processed/player_season_roles.csv: role per (player_id, season) for every regular with EA.
- data/processed/role_profiles.csv: each role's profile (relative strengths).
- data/processed/role_m1_agreement.csv: EA roles vs milestone 1's Wyscout roles, 2017/18.
- data/processed/role_k_selection.csv (with --k-table): stability per position and k.
- data/processed/transfer_role_features.csv: role-level competition features per transfer.
Method and time windows: ``src/features/eafc_roles.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.data.eafc import load_eafc
from src.data.transfermarkt import load_tables
from src.features import eafc_roles as er

ROOT = Path(__file__).resolve().parents[2]
RAW, INTERIM, OUT = ROOT / "data/raw", ROOT / "data/interim", ROOT / "data/processed"


def m1_agreement(roles: pd.DataFrame) -> pd.DataFrame:
    """Crosstab of EA roles (2017/18) with milestone 1's Wyscout roles, for players in both."""
    m1 = pd.read_csv(OUT / "player_roles.csv").merge(pd.read_csv(OUT / "wyscout_tm_link.csv"), on="wy_id")
    r = roles[roles.season == 2017].merge(m1[["player_id", "role"]].rename(columns={"role": "m1_role"}), on="player_id")
    return r


def main(k_table: bool = False) -> pd.DataFrame:
    ea = load_eafc(RAW / "eafc")
    tm = load_tables(RAW / "transfermarkt")
    reg = er.regular_seasons(tm["games"], tm["appearances"], range(2014, 2023))
    link = er.extend_link(ea, tm["players"], reg.player_id.unique(), pd.read_csv(INTERIM / "eafc_tm_link.csv"))
    link.to_csv(INTERIM / "eafc_tm_link_extended.csv", index=False)
    rows = reg.merge(link[["player_id", "ea_player_id"]], on="player_id").merge(er.ea_season_rows(ea),
                                                                              on=["ea_player_id", "season"])
    rows = rows[rows.broad_position.notna()].reset_index(drop=True)

    models = er.fit_roles(rows)
    unnamed = er.assign_roles(rows, models, {p: {j: f"{p}{j}" for j in range(k)} for p, k in er.ROLE_K.items()})
    names = er.names_from_anchors(unnamed, tm["players"].set_index("player_id")["name"])
    roles = er.assign_roles(rows, models, names)
    roles.to_csv(OUT / "player_season_roles.csv", index=False)
    er.role_profiles(rows, models, names).round(3).to_csv(OUT / "role_profiles.csv", index=False)

    agree = m1_agreement(roles)
    pd.crosstab(agree.role, agree.m1_role).to_csv(OUT / "role_m1_agreement.csv")
    if k_table:
        train = rows[rows.season.isin(list(er.TRAIN_SEASONS))]
        er.k_selection(train).round(3).to_csv(OUT / "role_k_selection.csv", index=False)

    t = pd.read_csv(OUT / "transfers_multiseason.csv", parse_dates=["transfer_date"])
    feats = er.role_squad_features(t, tm["games"], tm["appearances"], roles, tm["player_valuations"])
    assert len(feats) == len(t) and not feats.duplicated(er.KEY).any()
    feats.to_csv(OUT / "transfer_role_features.csv", index=False)

    print("EA links:", link.method.value_counts().to_dict())
    print(f"roles for {len(roles):,} player-seasons:", roles.role.value_counts().to_dict())
    for pos in er.ROLE_K:
        a = agree[agree.broad_position == pos]
        print(f"{pos} vs milestone 1 Wyscout roles (2017/18, n={len(a)}): ARI {adjusted_rand_score(a.m1_role, a.role):.3f}")
    print("transfer coverage:", {c: f"{feats[c].notna().mean():.1%}" for c in er.FEATURE_COLUMNS})
    return feats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="EA FC player roles and role-level competition features.")
    p.add_argument("--k-table", action="store_true", help="also compute the k-selection stability table (~5 min)")
    main(p.parse_args().k_table)
