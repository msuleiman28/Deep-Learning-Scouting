"""Build the multi-season transfer dataset (Plan.md, milestone 2, task M2.1).

Run from the repository root:

    python -m src.pipelines.build_transfers_multiseason                # transfers_multiseason.csv,
                                                                       # transfer_funnel_multiseason.csv
    python -m src.pipelines.build_transfers_multiseason --write-split  # also (re)writes split_multiseason.csv:
                                                                       # only after a decision changes the rows

One row per eligible transfer, for every feature season S in FEATURE_SEASONS
(S = the season's start year, so 2017 = 2017/18, as in Transfermarkt ``games.season``).
The funnel is milestone 1's (``build_transfers.build_dataset``), applied per season:

1. Transfers dated 15 May (S+1) to 15 Feb (S+2): the summer and winter windows after the
   feature season, so feature-season stats are strictly pre-transfer.
2. Club-to-club moves -> no loan returns -> first move per player *in that window* ->
   not a loan pass-through (D16) -> destination club with >= MIN_DEST_GAMES league games in
   the label window (league-only label, D2).
3. **Big-5 selling player (D13):** >= MIN_FEATURE_MINUTES league minutes in a big-5 league
   (BIG5) in season S, from Transfermarkt appearances. This replaces milestone 1's ">= 450
   Wyscout minutes" with the same threshold. It is measured on the player's own games, not on
   ``clubs.domestic_competition_id``, which is the club's league *today* (a relegated club would
   be misclassified).

A player can appear once per season window, so several times over the whole dataset.

Columns added for milestone 2: ``feature_season``, ``covid_label`` (D9: labels in the 2019/20
stoppage or the 2020/21 no-fans/5-subs season), ``subs_flag`` (D18: transfer window opens in 2021
or later, i.e. feature season >= 2020/21; disjoint from ``covid_label``, together they mark every
five-substitute label season), ``big5_minutes`` and ``big5_league`` (where the
feature-season minutes were played), ``sold_by_feature_club`` (the selling club is one he played
big-5 league minutes for in S; false e.g. when a loan player is sold on by his parent club).

``dest_league`` / ``from_league`` are each club's league in that season, from ``games`` (milestone
1's ``dest_comp`` used ``clubs.domestic_competition_id``, the club's league today: leaky, not used).

Time windows: feature-season columns describe season S, which ends before the window opens;
``age`` is taken at the transfer date; ``log_mv`` is the latest Transfermarkt valuation dated on or
before ``transfer_date - MV_LAG_DAYS`` (D19: keeps the June end-of-season update, drops valuations
that may react to the move itself; milestone 1 used "on or before the transfer date");
``y`` covers the 365 days after the transfer; ``prev_share_tm`` the 365 days before.

Not model inputs: ``market_value_in_eur`` and ``transfer_fee`` (from the transfers table, recorded
at the move), ``loan_return``, ``pass_through`` (selection rules), ``dest_games`` (label window),
``mv_date`` (date of the valuation behind ``log_mv``, for the leakage checks). The allowed model
inputs are listed in ``src/features/registry.py``.
``position`` is the player's position in the 2026 snapshot (no per-game positions in our tables):
a known limitation, see Plan.md section 9.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.transfermarkt import load_tables
from src.features.labels import PlayingTime, flag_loan_returns
from src.pipelines.build_transfers import (BAD_DEST, LABEL_DAYS, LEAGUE_ONLY, MIN_DEST_GAMES,
                                           PASS_THROUGH_DAYS)

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"

FEATURE_SEASONS = range(2014, 2023)   # 2014/15 ... 2022/23 (D7, D11)
BIG5 = {"GB1": "Premier League", "ES1": "LaLiga", "IT1": "Serie A", "L1": "Bundesliga", "FR1": "Ligue 1"}
MIN_FEATURE_MINUTES = 450             # same threshold as milestone 1's Wyscout minutes
COVID_SEASONS = {2018, 2019}          # D9: labels fall in 2019/20 (stoppage) or 2020/21 (no fans, 5 subs)
SUBS_FROM_SEASON = 2020               # D18: windows opening 15 May 2021 or later -> subs_flag = 1
MV_LAG_DAYS = 7                       # D19: valuation must be dated >= 7 days before the transfer
SPLIT_BY_SEASON = {**{s: "train" for s in range(2014, 2021)}, 2021: "val", 2022: "test"}   # D10
KEY = ["player_id", "transfer_date", "to_club_id"]


def window(season: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Transfer window after feature season ``season``: [15 May S+1, 15 Feb S+2)."""
    return pd.Timestamp(f"{season + 1}-05-15"), pd.Timestamp(f"{season + 2}-02-15")


def big5_minutes(games: pd.DataFrame, apps: pd.DataFrame) -> pd.DataFrame:
    """Big-5 league minutes per player, season and club, from Transfermarkt appearances.

    Returns one row per (player_id, season, club_id) with ``minutes`` and ``league``.
    """
    g = games.loc[games.competition_id.isin(BIG5) & (games.competition_type == "domestic_league"),
                  ["game_id", "season", "competition_id"]]
    a = apps[["game_id", "player_id", "player_club_id", "minutes_played"]].merge(g, on="game_id")
    return (a.groupby(["player_id", "season", "player_club_id"])
             .agg(minutes=("minutes_played", "sum"), league=("competition_id", "first"))
             .reset_index().rename(columns={"player_club_id": "club_id"}))


def club_league(games: pd.DataFrame) -> dict[tuple[int, int], str]:
    """{(club_id, season): domestic league competition_id}, from the club's league games that season."""
    g = games[games.competition_type == "domestic_league"]
    cg = pd.concat([g[["home_club_id", "season", "competition_id"]].set_axis(["club_id", "season", "comp"], axis=1),
                    g[["away_club_id", "season", "competition_id"]].set_axis(["club_id", "season", "comp"], axis=1)])
    m = cg.dropna().groupby(["club_id", "season"]).comp.agg(lambda s: s.mode().iat[0])
    return {(int(c), int(s)): v for (c, s), v in m.items()}


def load_inputs() -> dict:
    """Transfermarkt tables, feature-season minutes, the playing-time index and loan flags (~1-2 min)."""
    tm = load_tables(RAW / "transfermarkt")
    mins = big5_minutes(tm["games"], tm["appearances"])
    players = mins.loc[mins.season.isin(FEATURE_SEASONS), "player_id"].unique()
    return {
        "tm": tm, "mins": mins, "club_league": club_league(tm["games"]),
        "pt": PlayingTime(tm["games"], tm["appearances"], players, LEAGUE_ONLY),
        "tr": flag_loan_returns(tm["transfers"], pass_through_days=PASS_THROUGH_DAYS),
        "vals": tm["player_valuations"].dropna(subset=["date", "market_value_in_eur"]).sort_values("date"),
    }


def build_season(inp: dict, season: int) -> tuple[pd.DataFrame, dict[str, int]]:
    """Eligible transfers after one feature season, with label and baseline features, plus its funnel."""
    start, end = window(season)
    pt, tr = inp["pt"], inp["tr"]
    m = inp["mins"][inp["mins"].season == season]
    per_player = m.groupby("player_id").agg(big5_minutes=("minutes", "sum"),
                                            big5_league=("league", lambda s: s.mode().iat[0]))
    feature_clubs = set(zip(m.player_id, m.club_id))

    f = {}
    t = tr[(tr.transfer_date >= start) & (tr.transfer_date < end)]
    f[f"dated {start.date()} to {end.date()}"] = len(t)
    t = t[t.to_club_id.notna() & (t.to_club_id != t.from_club_id)
          & ~t.to_club_name.fillna("").str.contains(BAD_DEST, case=False)]
    f["  club-to-club moves"] = len(t)
    t = t[~t.loan_return]
    f["  excluding loan returns"] = len(t)
    t = t.sort_values("transfer_date").drop_duplicates("player_id").reset_index(drop=True)
    f["  first move per player"] = len(t)
    t = t[~t.pass_through].reset_index(drop=True)
    f[f"  not a loan pass-through (left again within {PASS_THROUGH_DAYS} days)"] = len(t)
    # Feature-season filter before the label, so the label is only computed for players in the index.
    t = t.join(per_player, on="player_id")
    t = t[t.big5_minutes >= MIN_FEATURE_MINUTES].reset_index(drop=True)
    f[f"  >= {MIN_FEATURE_MINUTES} big-5 league minutes in {season}/{str(season + 1)[2:]}"] = len(t)
    lab = [pt.share(r.player_id, r.to_club_id, r.transfer_date, r.transfer_date + pd.Timedelta(days=LABEL_DAYS))
           for r in t.itertuples()]
    t["y"] = [x[0] for x in lab]
    t["dest_games"] = [x[1] for x in lab]
    t = t[t.dest_games >= MIN_DEST_GAMES].reset_index(drop=True)
    f[f"  destination club covered (>= {MIN_DEST_GAMES} games)  ->  FINAL"] = len(t)
    t["prev_share_tm"] = [pt.share(r.player_id, r.from_club_id, r.transfer_date - pd.Timedelta(days=365),
                                   r.transfer_date)[0] for r in t.itertuples()]

    players = inp["tm"]["players"].set_index("player_id")
    t["age"] = (t.transfer_date - t.player_id.map(players["dob"])).dt.days / 365.25
    t["position"] = t.player_id.map(players["position"]).fillna("Unknown")
    # D19: latest valuation dated on or before transfer_date - MV_LAG_DAYS.
    look = t[["player_id"]].assign(mv_date=t.transfer_date - pd.Timedelta(days=MV_LAG_DAYS))
    vals = inp["vals"][["player_id", "date", "market_value_in_eur"]]
    mv = pd.merge_asof(look.reset_index().sort_values("mv_date"),
                       vals.assign(valuation_date=vals.date).rename(columns={"date": "mv_date"}),
                       on="mv_date", by="player_id", direction="backward").set_index("index")
    t["log_mv"] = np.log1p(mv["market_value_in_eur"].reindex(t.index))
    t["mv_date"] = mv["valuation_date"].reindex(t.index)   # audit column (M2.4), not a feature
    # League from the games of that season, not clubs.domestic_competition_id (the club's league in
    # 2026: leaky for clubs promoted or relegated since). Destination = season S+1, which contains the
    # whole window; selling club = season S.
    cl = inp["club_league"]
    t["dest_league"] = [cl.get((c, season + 1)) for c in t.to_club_id]
    t["from_league"] = [cl.get((c, season)) for c in t.from_club_id]
    t["sold_by_feature_club"] = [(p, c) in feature_clubs for p, c in zip(t.player_id, t.from_club_id)]
    t["feature_season"] = season
    t["covid_label"] = int(season in COVID_SEASONS)
    t["subs_flag"] = int(season >= SUBS_FROM_SEASON)
    return t, f


def build_dataset(inp: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All seasons stacked, plus the funnel as a table (steps x seasons)."""
    parts, funnels = [], {}
    for s in FEATURE_SEASONS:
        t, f = build_season(inp, s)
        parts.append(t)
        funnels[f"{s}/{str(s + 1)[2:]}"] = list(f.values())
        steps = [k.replace(f"{s}/{str(s + 1)[2:]}", "S").replace(str(window(s)[0].date()), "15 May")
                 .replace(str(window(s)[1].date()), "15 Feb") for k in f]
    data = pd.concat(parts, ignore_index=True)
    funnel = pd.DataFrame(funnels, index=steps)
    funnel["total"] = funnel.sum(axis=1)
    return data, funnel


def make_split(data: pd.DataFrame) -> pd.DataFrame:
    """Time-based split (D10): the split is a function of the feature season only."""
    return data.assign(split=data.feature_season.map(SPLIT_BY_SEASON))[KEY + ["feature_season", "split"]]


def main(out_dir: Path = OUT, write_split: bool = False) -> pd.DataFrame:
    inp = load_inputs()
    data, funnel = build_dataset(inp)
    print(funnel.to_string())
    out_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(out_dir / "transfers_multiseason.csv", index=False)
    funnel.rename_axis("step").to_csv(out_dir / "transfer_funnel_multiseason.csv")
    if write_split:
        make_split(data).to_csv(out_dir / "split_multiseason.csv", index=False)
    print("Saved transfers_multiseason.csv, transfer_funnel_multiseason.csv"
          + (", split_multiseason.csv" if write_split else "") + f" to {out_dir}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the multi-season transfer dataset (milestone 2).")
    parser.add_argument("--write-split", action="store_true",
                        help="also (re)write split_multiseason.csv; only after a decision changes the rows")
    parser.add_argument("--out-dir", type=Path, default=OUT, help="output folder (default data/processed)")
    a = parser.parse_args()
    main(a.out_dir, a.write_split)
