"""Export the small datasets the milestone 2 hand-in notebook reads (Plan.md, M2.12; D15 pattern).

Run from the repository root:

    python -m src.pipelines.export_milestone2

Builds the multi-season tables if they are missing, runs the leakage checks
(``src/pipelines/check_leakage.py``) and **refuses to export if any check fails**. Then writes
handin/milestone2/data/ (git-ignored). `python -m src.pipelines.package_milestone2` zips the hand-in; the
notebook imports nothing from src/ and downloads nothing.

Files:
- transfers.csv: the 2,865 transfers with the label y, the split, the F0 features, the flags, the
  leagues, the club and fit features (M2.9) and the audit dates (``mv_date``, ``fs_last_game_date``,
  the Elo snapshot dates, the last squad game and the latest incumbent valuation) for the leakage
  checks, the squad at the transfer date (E7, D30) with its audit columns (incumbents removed, the
  latest departure used), and the EA FC ratings (M2.8) with the date of the EA update used.
- funnel.csv: how the transfers were selected, per feature season.
- feature_windows.csv: the feature registry (every column, its role and its time window).
- leakage_checks.csv: the full check table, including the checks that need the raw tables.
- market_value_one_year_later.csv: ONLY for the leakage demo; never a feature.
- role_k_selection.csv, role_profiles.csv, role_m1_agreement.csv: the EA role clustering (D29):
  stability per k, each role's profile, and the comparison with milestone 1's Wyscout roles.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.download_data import download_all, download_eafc
from src.features.club_features import AUDIT_COLUMNS as CLUB_AUDIT
from src.features.eafc_roles import AUDIT_COLUMNS as ROLE_AUDIT
from src.features.registry import (CLUB, CLUB_FEATURES, CONTEXT, EA_FEATURES, EAFC, F0, FLAGS, NOT_FEATURES,
                                   ROLE_FEATURES, ROLES, SQUAD_AT_T)
from src.pipelines import build_club_features as bcf
from src.pipelines import build_eafc_features as bea
from src.pipelines import build_eafc_roles as ber
from src.pipelines import build_player_season_features as bps
from src.pipelines import build_transfers_multiseason as btm
from src.pipelines import check_leakage

HANDIN = btm.ROOT / "handin/milestone2/data"
PS_KEY = ["player_id", "feature_season"]
ID_COLUMNS = btm.KEY + ["player_name", "from_club_id", "from_club_name", "to_club_name", "feature_season"]
AUDIT_COLUMNS = ["mv_date", "fs_last_game_date"]


def feature_windows() -> pd.DataFrame:
    rows = ([{"column": c, "role": "F0 feature", "table": f.table, "window": f.window} for c, f in F0.items()]
            + [{"column": c, "role": "flag", "table": f.table, "window": f.window} for c, f in FLAGS.items()]
            + [{"column": c, "role": "context", "table": f.table, "window": f.window} for c, f in CONTEXT.items()]
            + [{"column": c, "role": "club feature", "table": f.table, "window": f.window} for c, f in CLUB_FEATURES.items()]
            + [{"column": c, "role": "squad at t feature", "table": f.table, "window": f.window} for c, f in SQUAD_AT_T.items()]
            + [{"column": c, "role": "EA feature", "table": f.table, "window": f.window} for c, f in EA_FEATURES.items()]
            + [{"column": c, "role": "role feature", "table": f.table, "window": f.window} for c, f in ROLE_FEATURES.items()]
            + [{"column": c, "role": "not a feature", "table": "", "window": w} for c, w in NOT_FEATURES.items()])
    return pd.DataFrame(rows)


def market_value_after(data: pd.DataFrame, days: int = 365) -> pd.DataFrame:
    """log market value on or before transfer_date + days. Post-transfer information: leakage demo only."""
    vals = pd.read_csv(btm.RAW / "transfermarkt/player_valuations.csv.gz", parse_dates=["date"])
    vals = vals.dropna(subset=["market_value_in_eur"]).sort_values("date")
    q = data[["player_id"]].assign(date=data.transfer_date + pd.Timedelta(days=days)).reset_index().sort_values("date")
    mv = pd.merge_asof(q, vals[["player_id", "date", "market_value_in_eur"]], on="date", by="player_id",
                       direction="backward").set_index("index").reindex(data.index)
    return data[btm.KEY].assign(log_mv_1y_after=np.log1p(mv.market_value_in_eur))


def main(handin: Path = HANDIN) -> None:
    """Export to ``handin`` (default handin/milestone2/data; the final submission reuses it, F7)."""
    download_all(quiet=True)
    download_eafc(quiet=True)   # needs a Kaggle token, see src/data/download_data.py
    if not (btm.OUT / "transfers_multiseason.csv").exists():
        btm.main()
    if not (btm.OUT / "player_season_features.csv").exists():
        bps.main()
    if not (btm.OUT / CLUB).exists():
        bcf.main()
    if not (btm.OUT / EAFC).exists():
        bea.main()
    if not (btm.OUT / ROLES).exists():
        ber.main(k_table=True)
    if check_leakage.main(demo=False) != 0:
        raise SystemExit("Leakage checks failed: fix them before exporting the hand-in data.")

    t = pd.read_csv(btm.OUT / "transfers_multiseason.csv", parse_dates=["transfer_date"])
    ps = pd.read_csv(btm.OUT / "player_season_features.csv")
    split = pd.read_csv(btm.OUT / "split_multiseason.csv", parse_dates=["transfer_date"])
    club = pd.read_csv(btm.OUT / CLUB, parse_dates=["transfer_date"])
    ea = pd.read_csv(btm.OUT / EAFC).drop(columns=["ea_player_id", "ea_fifa_version"])
    roles = pd.read_csv(btm.OUT / ROLES, parse_dates=["transfer_date"])
    data = (t.merge(ps, on=PS_KEY, how="left", validate="one_to_one")
             .merge(club, on=btm.KEY, how="left", validate="one_to_one")
             .merge(ea, on=PS_KEY, how="left", validate="one_to_one")
             .merge(roles, on=btm.KEY, how="left", validate="one_to_one")
             .merge(split[btm.KEY + ["split"]], on=btm.KEY, how="left", validate="one_to_one"))
    if data.split.isna().any():
        raise ValueError("some transfers are not in split_multiseason.csv")
    data = data.sort_values(["feature_season", "transfer_date", "player_id"]).reset_index(drop=True)

    columns = (ID_COLUMNS + ["split", "y"] + list(F0) + list(FLAGS) + list(CONTEXT) + list(CLUB_FEATURES)
               + list(SQUAD_AT_T)
               + list(EA_FEATURES) + list(ROLE_FEATURES) + AUDIT_COLUMNS + CLUB_AUDIT + ["ea_update_date"] + ROLE_AUDIT)
    handin.mkdir(parents=True, exist_ok=True)
    data[columns].to_csv(handin / "transfers.csv", index=False)
    pd.read_csv(btm.OUT / "transfer_funnel_multiseason.csv").to_csv(handin / "funnel.csv", index=False)
    feature_windows().to_csv(handin / "feature_windows.csv", index=False)
    pd.read_csv(btm.OUT / "leakage_checks.csv").to_csv(handin / "leakage_checks.csv", index=False)
    market_value_after(data).to_csv(handin / "market_value_one_year_later.csv", index=False)
    for name in ["role_k_selection.csv", "role_profiles.csv", "role_m1_agreement.csv"]:   # D29, small summaries
        pd.read_csv(btm.OUT / name).to_csv(handin / name, index=False)

    sizes = {p.name: p.stat().st_size for p in sorted(handin.glob("*.csv"))}
    print(f"\nWrote {len(sizes)} files to {handin} ({sum(sizes.values()) / 1e3:.0f} KB):")
    for name, size in sizes.items():
        print(f"  {name:36s} {size / 1e3:6.0f} KB")


if __name__ == "__main__":
    main()
