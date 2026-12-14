"""Build data/processed/scouting_example.csv: the worked scouting example (Plan.md, F5, D34).

Run from the repository root, after the milestone 2 build pipelines:

    python -m src.pipelines.build_scouting_example

One club, Chelsea (the team's choice, D34), and every candidate centre-back it could have signed in the
summer 2022 window. Each candidate becomes a **pseudo-transfer** (``to_club_id`` = the club, transfer date
t = 2022-07-01, feature season S = 2021/22) whose model inputs are computed with the same code and
time windows as the real transfers':

- F0: league games of S dated before t (``src/features/player_season.py``); ``prev_share_tm`` over
  [t - 365 days, t) at his current club (``src/features/labels.py``); age at t; the latest market
  value dated on or before t - 7 days; position from the 2026 snapshot (known limitation).
- ``subs_flag`` = 1 (S >= 2020/21), as for every validation transfer.
- Club and fit features: ``src/features/club_features.club_features`` (Elo on or before t - 1 day,
  the destination's squad from S's games before t, valuations on or before t - 7 days).

"His current club" (the selling club of the pseudo-transfer) is the club of his last league game in
S dated before t. Candidates (D34): >= 450 big-5 league minutes in S (the funnel's rule), position
``Defender`` and an EA centre-back role (defensive, ball-playing or aerial) in S, not at the club,
with a market value.

What actually happened (his real move in the window after S, and its label if it is one of our
validation transfers) is added in ``actual_*`` columns for the notebook to show **after** the
ranking. They are never inputs. ``check_leakage.py`` checks every date behind the inputs.
"""

from __future__ import annotations

import pandas as pd

from src.data.transfermarkt import load_tables
from src.features.club_context import load_elo, match_clubs_to_elo
from src.features.club_features import FEATURE_COLUMNS as CLUB_COLUMNS
from src.features.club_features import club_features, latest_value
from src.features.labels import PlayingTime, flag_loan_returns
from src.features.player_season import FEATURE_COLUMNS as SEASON_COLUMNS
from src.features.player_season import league_season_totals, player_season_features
from src.pipelines.build_club_features import ELO_ACTIVE
from src.pipelines.build_transfers import BAD_DEST, LEAGUE_ONLY, PASS_THROUGH_DAYS
from src.pipelines.build_transfers_multiseason import MIN_FEATURE_MINUTES, ROOT, big5_minutes, window

RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
SEASON = 2021                                   # feature season S = 2021/22 (validation)
T = pd.Timestamp("2022-07-01")                  # the pseudo-transfers' date (D34)
CLUB_ID = 631                                   # Chelsea FC (D34: the team's choice)
POSITION = "Defender"
ROLES = ["Defensive centre-back", "Ball-playing centre-back", "Aerial centre-back"]
INPUTS = (["prev_share_tm", "age", "log_mv", "position"] + SEASON_COLUMNS + ["subs_flag"]
          + ["to_elo", "from_elo", "elo_step", "dest_pos_fte", "dest_pos_mv_rank", "mv_vs_dest_squad"])
AUDIT = ["mv_date", "fs_last_game_date", "to_elo_date", "from_elo_date", "dest_last_game_date", "dest_mv_last_date"]


def current_club(tm: dict, player_ids) -> pd.Series:
    """The club of each player's last league game in S dated before T."""
    g = tm["games"].loc[(tm["games"].competition_type == "domestic_league") & (tm["games"].season == SEASON)
                        & (tm["games"].date < T), ["game_id", "date"]]
    a = tm["appearances"].loc[tm["appearances"].player_id.isin(set(player_ids)) & (tm["appearances"].minutes_played > 0),
                              ["game_id", "player_id", "player_club_id"]].merge(g, on="game_id")
    return a.sort_values("date").groupby("player_id").player_club_id.last()


def candidates(tm: dict, club: int) -> pd.DataFrame:
    """The candidate pool (D34) as pseudo-transfers with their F0 inputs."""
    b5 = big5_minutes(tm["games"], tm["appearances"])
    mins = b5[b5.season == SEASON].groupby("player_id").minutes.sum()
    pool = pd.DataFrame({"player_id": mins[mins >= MIN_FEATURE_MINUTES].index})
    players = tm["players"].set_index("player_id")
    pool["position"] = pool.player_id.map(players["position"]).fillna("Unknown")
    roles = pd.read_csv(OUT / "player_season_roles.csv")
    roles = roles[roles.season == SEASON].set_index("player_id")
    pool["role"] = pool.player_id.map(roles["role"])
    pool["role_ea_update"] = pool.player_id.map(roles["update_as_of"])
    pool = pool[(pool.position == POSITION) & pool.role.isin(ROLES)].reset_index(drop=True)

    pool["from_club_id"] = pool.player_id.map(current_club(tm, pool.player_id))
    pool = pool[pool.from_club_id.notna() & (pool.from_club_id != club)].reset_index(drop=True)
    pool["to_club_id"] = club
    pool["transfer_date"] = T
    pool["feature_season"] = SEASON
    pool["subs_flag"] = 1

    pool["age"] = (T - pool.player_id.map(players["dob"])).dt.days / 365.25
    mv = latest_value(pool.player_id, pool.transfer_date, tm["player_valuations"])
    pool["log_mv"], pool["mv_date"] = mv["log_mv"].values, mv["mv_date"].values
    pool = pool[pool.log_mv.notna()].reset_index(drop=True)

    cut = pool[["player_id", "feature_season"]].assign(cutoff=T)
    season = player_season_features(league_season_totals(tm["games"], tm["appearances"], [SEASON], cut))
    pool = pool.merge(season, on=["player_id", "feature_season"], how="left", validate="one_to_one")

    pt = PlayingTime(tm["games"], tm["appearances"], pool.player_id, LEAGUE_ONLY)
    pool["prev_share_tm"] = [pt.share(p, c, T - pd.Timedelta(days=365), T)[0]
                             for p, c in zip(pool.player_id, pool.from_club_id)]
    return pool


def actual_moves(tm: dict, pool: pd.DataFrame) -> pd.DataFrame:
    """What happened (never an input): his first real move in the window after S, and its label if it is
    a validation transfer in our dataset. As in the transfer funnel, loan returns, loan pass-throughs
    and moves to no club ("Without Club", retired, ...) are not moves (a loanee going back to his
    parent club hasn't been signed by it)."""
    start, end = window(SEASON)
    tr = flag_loan_returns(tm["transfers"], pass_through_days=PASS_THROUGH_DAYS)
    tr = tr[(tr.transfer_date >= start) & (tr.transfer_date < end) & (tr.from_club_id != tr.to_club_id)
            & ~tr.to_club_name.fillna("").str.contains(BAD_DEST, case=False)      # e.g. "Without Club"
            & ~tr.loan_return & ~tr.pass_through]
    first = tr.sort_values("transfer_date").drop_duplicates("player_id").set_index("player_id")
    ours = pd.read_csv(OUT / "transfers_multiseason.csv", parse_dates=["transfer_date"])
    ours = ours[ours.feature_season == SEASON].set_index("player_id")
    return pd.DataFrame({
        "actual_move_date": pool.player_id.map(first["transfer_date"]),
        "actual_to_club_name": pool.player_id.map(first["to_club_name"]),
        "actual_to_club_id": pool.player_id.map(first["to_club_id"]),
        "actual_y": pool.player_id.map(ours["y"]),   # only for moves in our transfer dataset
    }, index=pool.index)


def main() -> pd.DataFrame:
    tm = load_tables(RAW / "transfermarkt")
    elo = load_elo(RAW / "clubelo/EloRatings.csv")
    pool = candidates(tm, CLUB_ID)

    clubs = pd.unique(pd.concat([pool.from_club_id, pool.to_club_id]).dropna())
    link = match_clubs_to_elo(clubs, tm["clubs"], tm["transfers"], elo, ELO_ACTIVE)
    cf = club_features(pool, tm, elo, link)
    out = pool.merge(cf.drop(columns=[c for c in CLUB_COLUMNS if c not in INPUTS]),
                     on=["player_id", "transfer_date", "to_club_id"], how="left", validate="one_to_one")
    names = tm["clubs"].set_index("club_id")["name"]
    out["player_name"] = out.player_id.map(tm["players"].set_index("player_id")["name"])
    out["from_club_name"] = out.from_club_id.map(names)
    out["to_club_name"] = out.to_club_id.map(names)
    out = pd.concat([out, actual_moves(tm, out)], axis=1)

    ids = ["player_id", "player_name", "from_club_id", "from_club_name", "to_club_id", "to_club_name",
           "transfer_date", "feature_season", "role"]
    out = out[ids + INPUTS + AUDIT + ["role_ea_update", "actual_move_date", "actual_to_club_id",
                                      "actual_to_club_name", "actual_y"]]
    out = out.sort_values("player_id").reset_index(drop=True)
    out.to_csv(OUT / "scouting_example.csv", index=False)
    print(f"destination: {out.to_club_name.iat[0]}; {len(out)} candidate centre-backs; roles {out.role.value_counts().to_dict()}")
    print("coverage:", {c: f"{out[c].notna().mean():.0%}" for c in INPUTS if out[c].isna().any()} or "complete")
    print(f"Saved {OUT / 'scouting_example.csv'}")
    return out


if __name__ == "__main__":
    main()
