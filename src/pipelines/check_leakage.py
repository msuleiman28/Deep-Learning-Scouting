"""Leakage and split checks for the multi-season dataset (Plan.md, milestone 2, task M2.4).

Run from the repository root, after the two build pipelines:

    python -m src.pipelines.build_transfers_multiseason
    python -m src.pipelines.build_player_season_features
    python -m src.pipelines.check_leakage            # checks + leakage demo
    python -m src.pipelines.check_leakage --no-demo  # checks only

Re-run after every new feature. Each check recomputes what it tests from the raw Transfermarkt
tables, independently of the pipeline code where that is practical, and prints PASS / FAIL (and
INFO / WARN for things that are reported, not tested). The script exits with status 1 if any check
fails, and writes the table to ``data/processed/leakage_checks.csv`` for the hand-in.

The leakage demo repeats milestone 1's: linear regression on F0 with the market value at the
transfer vs one year after it. It is scored on the **validation** season: the test season is used
once, in M2.11.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.transfermarkt import load_tables
from src.features.registry import ALL_FEATURES, CLUB, EAFC, F0, NOT_FEATURES, PLAYER_SEASON, ROLES, TRANSFERS
from src.pipelines.build_transfers_multiseason import (KEY, LABEL_DAYS, MV_LAG_DAYS, SPLIT_BY_SEASON)

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
EXPECTED_SPLIT = {"train": 1854, "val": 486, "test": 525}   # M2.2, committed 2026-12-01
WINDOW_SAMPLE, SEED = 100, 42
PS_KEY = ["player_id", "feature_season"]
SCOUTING = "scouting_example.csv"   # F5, D34


class Report:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, group: str, check: str, status: str | bool, detail: str = "") -> None:
        if isinstance(status, (bool, np.bool_)):
            status = "PASS" if status else "FAIL"
        self.rows.append({"group": group, "check": check, "status": status, "detail": detail})

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    @property
    def failed(self) -> bool:
        return any(r["status"] == "FAIL" for r in self.rows)


def load() -> dict:
    t = pd.read_csv(OUT / TRANSFERS, parse_dates=["transfer_date", "mv_date"])
    return {
        "t": t,
        "split": pd.read_csv(OUT / "split_multiseason.csv", parse_dates=["transfer_date"]),
        "ps": pd.read_csv(OUT / PLAYER_SEASON),
        "club": pd.read_csv(OUT / CLUB, parse_dates=["transfer_date", "to_elo_date", "from_elo_date",
                                                      "dest_last_game_date", "dest_mv_last_date",
                                                      "dest_last_departure_date"]),
        "funnel": pd.read_csv(OUT / "transfer_funnel_multiseason.csv"),
        "ea": pd.read_csv(OUT / EAFC, parse_dates=["ea_update_date"]),
        "ea_link": pd.read_csv(ROOT / "data/interim/eafc_tm_link.csv"),
        "roles": pd.read_csv(OUT / ROLES, parse_dates=["transfer_date", "role_ea_update", "dest_role_last_game",
                                                        "dest_role_mv_last_date"]),
        "tm": load_tables(RAW / "transfermarkt"),
    }


def load_scouting(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or OUT / SCOUTING, parse_dates=["transfer_date", "mv_date", "fs_last_game_date", "to_elo_date",
                                                         "from_elo_date", "dest_last_game_date", "dest_mv_last_date",
                                                         "role_ea_update"])


def league_apps(tm: dict) -> pd.DataFrame:
    """Raw league appearances with the game's date and season (independent of src/features)."""
    g = tm["games"].loc[tm["games"].competition_type == "domestic_league",
                        ["game_id", "season", "date", "home_club_id", "away_club_id"]]
    a = tm["appearances"][["game_id", "player_id", "player_club_id", "minutes_played", "goals"]]
    return a.merge(g.rename(columns={"date": "game_date"}), on="game_id")


def check_split(r: Report, t: pd.DataFrame, split: pd.DataFrame) -> None:
    g = "split"
    a = t[KEY + ["feature_season"]].sort_values(KEY).reset_index(drop=True)
    b = split[KEY + ["feature_season"]].sort_values(KEY).reset_index(drop=True)
    r.add(g, "split file has exactly the transfer rows", a.equals(b), f"{len(a):,} transfers, {len(b):,} split rows")
    r.add(g, "split is a function of the feature season only",
          bool((split.split == split.feature_season.map(SPLIT_BY_SEASON)).all()))
    r.add(g, "no transfer in two splits", not split.duplicated(KEY).any())
    counts = split.split.value_counts().to_dict()
    r.add(g, "split sizes unchanged since the split was saved", counts == EXPECTED_SPLIT,
          " / ".join(f"{k} {counts.get(k, 0):,}" for k in EXPECTED_SPLIT))
    s = split.groupby("player_id").split.agg(set)
    r.add(g, "players in both train and test (different seasons)", "INFO",
          f"{s.map(lambda x: {'train', 'test'} <= x).sum():,} players")


def check_duplicates(r: Report, t: pd.DataFrame, ps: pd.DataFrame) -> None:
    g = "duplicates"
    r.add(g, "transfer key unique", not t.duplicated(KEY).any(), f"key {KEY}")
    r.add(g, "one transfer per player per feature season", not t.duplicated(PS_KEY).any())
    r.add(g, "player-season key unique", not ps.duplicated(PS_KEY).any())
    j = t[PS_KEY].merge(ps[PS_KEY], on=PS_KEY, how="left", indicator=True)
    r.add(g, "every transfer has exactly one player-season row",
          len(j) == len(t) and bool(j._merge.eq("both").all()), f"{j._merge.eq('both').sum():,} / {len(t):,}")


def check_season_features(r: Report, t: pd.DataFrame, ps: pd.DataFrame, la: pd.DataFrame) -> None:
    g = "season features"
    a = la[la.minutes_played > 0].merge(t[PS_KEY + ["transfer_date"]],
                                        left_on=["player_id", "season"], right_on=PS_KEY)
    key = ["player_id", "transfer_date"]
    after_t = a[a.game_date >= a.transfer_date]
    window_start = pd.to_datetime((a.feature_season + 1).astype(str) + "-05-15")
    late = a[(a.game_date >= window_start) & (a.game_date < a.transfer_date)]
    r.add(g, "feature-season games on/after the transfer date (excluded)", "INFO",
          f"{after_t[key].drop_duplicates().shape[0]} transfers, {after_t.minutes_played.sum():,.0f} minutes")
    r.add(g, "feature-season games after 15 May but before the transfer (allowed)", "INFO",
          f"{late[key].drop_duplicates().shape[0]:,} transfers, {late.minutes_played.sum():,.0f} minutes")
    pre = (a[a.game_date < a.transfer_date].groupby(PS_KEY)
           .agg(minutes=("minutes_played", "sum"), goals=("goals", "sum")).reset_index())
    m = (t[PS_KEY + ["transfer_date"]].merge(ps, on=PS_KEY).merge(pre, on=PS_KEY, how="left")
         .fillna({"minutes": 0, "goals": 0}))
    r.add(g, "fs_league_minutes = raw league minutes before the transfer date",
          bool(np.allclose(m.fs_league_minutes, m.minutes)),
          f"max abs diff {np.abs(m.fs_league_minutes - m.minutes).max():.0f} minutes")
    r.add(g, "fs_goals_p90 = raw league goals before the transfer date, per 90",
          bool(np.allclose(m.fs_goals_p90 * m.fs_league_minutes / 90, m.goals)))
    last = pd.to_datetime(m.fs_last_game_date)
    r.add(g, "last game counted in the season features is before the transfer date",
          bool((last < m.transfer_date).all()), f"min gap {(m.transfer_date - last).dt.days.min()} days")


def check_market_value(r: Report, t: pd.DataFrame, vals: pd.DataFrame) -> None:
    g = "market value"
    has = t.mv_date.notna()
    lag = (t.transfer_date - t.mv_date).dt.days
    r.add(g, f"valuation dated >= {MV_LAG_DAYS} days before the transfer", bool((lag[has] >= MV_LAG_DAYS).all()),
          f"min gap {lag.min():.0f} days, median {lag.median():.0f}")
    # Independent recomputation: latest valuation on or before t - lag, per transfer.
    v = vals.dropna(subset=["date", "market_value_in_eur"])
    m = t[["player_id", "transfer_date", "log_mv"]].merge(v[["player_id", "date", "market_value_in_eur"]], on="player_id")
    m = m[m.date <= m.transfer_date - pd.Timedelta(days=MV_LAG_DAYS)]
    latest = m.sort_values("date").groupby(["player_id", "transfer_date"]).tail(1)
    chk = t[["player_id", "transfer_date", "log_mv"]].merge(latest, on=["player_id", "transfer_date"], how="left",
                                                           suffixes=("", "_raw"))
    ok = np.isclose(chk.log_mv, np.log1p(chk.market_value_in_eur)) | (chk.log_mv.isna() & chk.market_value_in_eur.isna())
    r.add(g, "log_mv = the latest such valuation, recomputed from raw", bool(ok.all()), f"{(~ok).sum()} mismatches")
    r.add(g, "transfers without a valuation", "INFO", f"{t.log_mv.isna().sum()}")


def share(la: pd.DataFrame, games: pd.DataFrame, pid: int, club: float, start, end) -> float:
    """Independent playing-time share: league minutes / (90 x club league games) in [start, end)."""
    if pd.isna(club):
        return np.nan
    gw = games[((games.home_club_id == club) | (games.away_club_id == club))
               & (games.date >= start) & (games.date < end)]
    if len(gw) == 0:
        return np.nan
    mins = la.loc[(la.player_id == pid) & (la.player_club_id == club) & (la.game_date >= start)
                  & (la.game_date < end), "minutes_played"].fillna(0).sum()
    return min(mins / (90 * len(gw)), 1.0)


def check_windows(r: Report, t: pd.DataFrame, la: pd.DataFrame, tm: dict) -> None:
    g = "label and windows"
    games = tm["games"][tm["games"].competition_type == "domestic_league"]
    s = t.sample(min(WINDOW_SAMPLE, len(t)), random_state=SEED)
    la_s = la[la.player_id.isin(set(s.player_id))]
    days = pd.Timedelta(days=LABEL_DAYS)
    y = [share(la_s, games, p, c, d, d + days) for p, c, d in zip(s.player_id, s.to_club_id, s.transfer_date)]
    prev = [share(la_s, games, p, c, d - pd.Timedelta(days=365), d)
            for p, c, d in zip(s.player_id, s.from_club_id, s.transfer_date)]
    for name, got, want in [("y", s.y, y), ("prev_share_tm", s.prev_share_tm, prev)]:
        got, want = np.asarray(got, float), np.asarray(want, float)
        ok = np.isclose(got, want) | (np.isnan(got) & np.isnan(want))
        window = "[t, t + 365 days) at the destination" if name == "y" else "[t - 365 days, t) at the selling club"
        r.add(g, f"{name} recomputed from raw on {len(s)} random transfers: {window}", bool(ok.all()),
              f"{(~ok).sum()} mismatches")


def check_club_features(r: Report, t: pd.DataFrame, club: pd.DataFrame, la: pd.DataFrame, tm: dict) -> None:
    g = "club features"
    m = t[KEY + ["feature_season", "position"]].merge(club, on=KEY, how="left", indicator=True)
    r.add(g, "every transfer has exactly one club-feature row",
          len(m) == len(t) and bool(m._merge.eq("both").all()) and not club.duplicated(KEY).any())
    for col in ["to_elo_date", "from_elo_date"]:
        ok = m[col].isna() | (m[col] <= m.transfer_date - pd.Timedelta(days=1))
        r.add(g, f"{col.replace('_date', '')}: ClubElo snapshot on or before t - 1 day", bool(ok.all()),
              f"{(~ok).sum()} violations")
    ok = m.dest_last_game_date.isna() | (m.dest_last_game_date < m.transfer_date)
    r.add(g, "squad features: last destination game counted is before the transfer", bool(ok.all()),
          f"min gap {(m.transfer_date - m.dest_last_game_date).dt.days.min():.0f} days")
    ok = m.dest_mv_last_date.isna() | (m.dest_mv_last_date <= m.transfer_date - pd.Timedelta(days=MV_LAG_DAYS))
    r.add(g, f"incumbents' valuations dated >= {MV_LAG_DAYS} days before the transfer", bool(ok.all()),
          f"min gap {(m.transfer_date - m.dest_mv_last_date).dt.days.min():.0f} days")
    # Independent recomputation of dest_pos_fte on a sample, straight from the raw tables.
    pos = tm["players"].set_index("player_id")["position"]
    games = tm["games"][tm["games"].competition_type == "domestic_league"]
    s = m.sample(min(WINDOW_SAMPLE, len(m)), random_state=SEED)
    want = []
    for row in s.itertuples():
        gw = games[((games.home_club_id == row.to_club_id) | (games.away_club_id == row.to_club_id))
                   & (games.season == row.feature_season) & (games.date < row.transfer_date)]
        if len(gw) == 0:
            want.append(np.nan)
            continue
        a = la[la.game_id.isin(set(gw.game_id)) & (la.player_club_id == row.to_club_id)
               & (la.player_id != row.player_id) & (la.minutes_played > 0)]
        same = a.player_id.map(pos).fillna("Unknown") == row.position
        want.append(a.loc[same, "minutes_played"].sum() / (90 * len(gw)))
    got, want = s.dest_pos_fte.to_numpy(float), np.asarray(want, float)
    ok = np.isclose(got, want) | (np.isnan(got) & np.isnan(want))
    r.add(g, f"dest_pos_fte recomputed from raw on {len(s)} random transfers", bool(ok.all()), f"{(~ok).sum()} mismatches")
    cov = {c: f"{club[c].notna().mean():.0%}" for c in ["to_elo", "from_elo", "dest_pos_fte", "dest_pos_mv_rank"]}
    r.add(g, "coverage (missing = club not linked to ClubElo, or no tracked league games in S)", "INFO",
          ", ".join(f"{k} {v}" for k, v in cov.items()))


def departed_raw(moves: pd.DataFrame, pid: int, dest: float, last_game, t) -> bool:
    """The squad-at-t rule, written independently: his latest move to/from the destination in (last game, t) leaves it."""
    m = moves[(moves.player_id == pid) & (moves.transfer_date > last_game) & (moves.transfer_date < t)
              & (moves.from_club_id != moves.to_club_id) & ((moves.from_club_id == dest) | (moves.to_club_id == dest))]
    if m.empty:
        return False
    last = m[m.transfer_date == m.transfer_date.max()]
    return not (last.to_club_id == dest).any()   # an arrival on the latest date means he is back


def check_squad_at_t(r: Report, t: pd.DataFrame, club: pd.DataFrame, la: pd.DataFrame, tm: dict) -> None:
    g = "squad at t"
    m = t[KEY + ["feature_season", "position"]].merge(club, on=KEY, how="left")
    has = m.dest_last_departure_date.notna()
    ok = ~has | (m.dest_last_departure_date < m.transfer_date)
    r.add(g, "every departure used is dated strictly before the transfer", bool(ok.all()),
          f"{(~ok).sum()} violations; min gap {(m.transfer_date - m.dest_last_departure_date).dt.days.min():.0f} days")
    r.add(g, "a departure date is recorded exactly when incumbents were removed",
          bool((has == (m.dest_n_departed.fillna(0) > 0)).all()))
    both = m.dest_pos_fte.notna()
    r.add(g, "removing incumbents never raises the depth: dest_pos_fte_at_t <= dest_pos_fte",
          bool((m.dest_pos_fte_at_t[both] <= m.dest_pos_fte[both] + 1e-12).all() and m.dest_pos_fte_at_t[~both].isna().all()))
    # Independent recomputation of the removal and of dest_pos_fte_at_t on a sample, from the raw tables.
    pos = tm["players"].set_index("player_id")["position"]
    games = tm["games"][tm["games"].competition_type == "domestic_league"]
    moves = tm["transfers"]
    s = m.sample(min(WINDOW_SAMPLE, len(m)), random_state=SEED + 1)
    want_fte, want_n = [], []
    for row in s.itertuples():
        gw = games[((games.home_club_id == row.to_club_id) | (games.away_club_id == row.to_club_id))
                   & (games.season == row.feature_season) & (games.date < row.transfer_date)]
        if len(gw) == 0:
            want_fte.append(np.nan)
            want_n.append(np.nan)
            continue
        a = la[la.game_id.isin(set(gw.game_id)) & (la.player_club_id == row.to_club_id)
               & (la.player_id != row.player_id) & (la.minutes_played > 0)]
        inc = a.groupby("player_id").agg(minutes=("minutes_played", "sum"), last_game=("game_date", "max"))
        gone = pd.Series([departed_raw(moves, p, row.to_club_id, lg, row.transfer_date)
                          for p, lg in zip(inc.index, inc.last_game)], index=inc.index, dtype=bool)
        kept = inc[~gone]
        same = kept.index.map(pos).fillna("Unknown") == row.position
        want_fte.append(kept.minutes[same].sum() / (90 * len(gw)))
        want_n.append(gone.sum())
    for name, got, want in [("dest_pos_fte_at_t", s.dest_pos_fte_at_t, want_fte), ("dest_n_departed", s.dest_n_departed, want_n)]:
        got, want = np.asarray(got, float), np.asarray(want, float)
        ok = np.isclose(got, want) | (np.isnan(got) & np.isnan(want))
        r.add(g, f"{name} recomputed from raw on {len(s)} random transfers", bool(ok.all()), f"{(~ok).sum()} mismatches")
    n = m.dest_n_departed
    r.add(g, "incumbents removed (left the destination before t)", "INFO",
          f"{n.sum():,.0f} in {(n > 0).sum():,} transfers; median {n.median():.0f} per transfer")
    r.add(g, "departures Transfermarkt may miss (recorded move between two other clubs; kept)", "INFO",
          f"{m.dest_n_moved_elsewhere.sum():,.0f} incumbents in {(m.dest_n_moved_elsewhere > 0).sum():,} transfers")


def check_eafc(r: Report, t: pd.DataFrame, ea: pd.DataFrame, link: pd.DataFrame) -> None:
    g = "EA FC"
    r.add(g, "EA link: each Transfermarkt and each EA id used at most once",
          not link.player_id.duplicated().any() and not link.ea_player_id.duplicated().any(),
          ", ".join(f"{k} {v:,}" for k, v in link.method.value_counts().items()))
    m = t[PS_KEY + ["transfer_date"]].merge(ea, on=PS_KEY, how="left", indicator=True)
    r.add(g, "every transfer has exactly one EA player-season row",
          len(m) == len(t) and bool(m._merge.eq("both").all()) and not ea.duplicated(PS_KEY).any())
    cutoff = pd.to_datetime((m.feature_season + 1).astype(str) + "-05-15")
    ok = m.ea_update_date.isna() | (m.ea_update_date <= cutoff)
    r.add(g, "EA update dated on or before 15 May before the window", bool(ok.all()),
          f"{(~ok).sum()} violations; min gap to the transfer {(m.transfer_date - m.ea_update_date).dt.days.min():.0f} days")
    r.add(g, "ea_available = 1 exactly when an EA update is used",
          bool((m.ea_available == m.ea_update_date.notna().astype(int)).all()))
    r.add(g, "EA coverage of the transfers", "INFO", f"{m.ea_available.mean():.1%}")


def check_roles(r: Report, t: pd.DataFrame, roles: pd.DataFrame) -> None:
    g = "roles"
    m = t[KEY + ["feature_season"]].merge(roles, on=KEY, how="left", indicator=True)
    r.add(g, "every transfer has exactly one role-feature row",
          len(m) == len(t) and bool(m._merge.eq("both").all()) and not roles.duplicated(KEY).any())
    cutoff = pd.to_datetime((m.feature_season + 1).astype(str) + "-05-15")
    ok = m.role_ea_update.isna() | (m.role_ea_update <= cutoff)
    r.add(g, "role from an EA update on or before 15 May before the window", bool(ok.all()), f"{(~ok).sum()} violations")
    ok = m.dest_role_last_game.isna() | (m.dest_role_last_game < m.transfer_date)
    r.add(g, "role features: last destination game counted is before the transfer", bool(ok.all()))
    ok = m.dest_role_mv_last_date.isna() | (m.dest_role_mv_last_date <= m.transfer_date - pd.Timedelta(days=MV_LAG_DAYS))
    r.add(g, f"role features: valuations dated >= {MV_LAG_DAYS} days before the transfer", bool(ok.all()))
    r.add(g, "coverage", "INFO", ", ".join(f"{c} {roles[c].notna().mean():.0%}" for c in ["role", "dest_role_fte", "dest_role_mv_rank"]))


def check_scouting(r: Report, s: pd.DataFrame, la: pd.DataFrame, tm: dict) -> None:
    """The scouting example's pseudo-transfers (F5, D34): the same time windows as the transfers'."""
    from src.pipelines.build_scouting_example import INPUTS, SEASON, T
    g = "scouting example"
    day = pd.Timedelta(days=1)
    r.add(g, "one row per candidate, one destination, t = the window's start, feature season S",
          not s.player_id.duplicated().any() and s.to_club_id.nunique() == 1
          and bool((s.transfer_date == T).all()) and bool((s.feature_season == SEASON).all()), f"{len(s)} candidates")
    r.add(g, "no candidate is already at the destination", bool((s.from_club_id != s.to_club_id).all()))
    r.add(g, "every input is a registered feature; the actual_* outcome columns are not",
          set(INPUTS) <= set(ALL_FEATURES) and not {c for c in s.columns if c.startswith("actual_")} & set(ALL_FEATURES))
    dates = {
        "last game in the season features before t": s.fs_last_game_date < s.transfer_date,
        f"valuation on or before t - {MV_LAG_DAYS} days": s.mv_date <= s.transfer_date - MV_LAG_DAYS * day,
        "ClubElo snapshots on or before t - 1 day": (s.to_elo_date <= s.transfer_date - day)
                                                    & (s.from_elo_date.isna() | (s.from_elo_date <= s.transfer_date - day)),
        "last destination game in the squad features before t": s.dest_last_game_date < s.transfer_date,
        f"incumbents' valuations on or before t - {MV_LAG_DAYS} days": s.dest_mv_last_date <= s.transfer_date - MV_LAG_DAYS * day,
        "EA role from an update on or before 15 May": s.role_ea_update <= pd.Timestamp(f"{SEASON + 1}-05-15"),
    }
    for name, ok in dates.items():
        r.add(g, name, bool(ok.all()), f"{(~ok).sum()} violations")
    # Independent recomputations from the raw tables
    a = la[(la.minutes_played > 0) & (la.season == SEASON) & (la.game_date < T) & la.player_id.isin(set(s.player_id))]
    mins = a.groupby("player_id").minutes_played.sum().reindex(s.player_id).fillna(0).to_numpy()
    r.add(g, "fs_league_minutes = raw league minutes of S before t", bool(np.allclose(s.fs_league_minutes, mins)),
          f"max abs diff {np.abs(s.fs_league_minutes.to_numpy() - mins).max():.0f}")
    games = tm["games"][tm["games"].competition_type == "domestic_league"]
    la_s = la[la.player_id.isin(set(s.player_id))]
    prev = np.array([share(la_s, games, p, c, T - pd.Timedelta(days=365), T) for p, c in zip(s.player_id, s.from_club_id)])
    ok = np.isclose(s.prev_share_tm, prev) | (s.prev_share_tm.isna() & np.isnan(prev))
    r.add(g, "prev_share_tm recomputed from raw: [t - 365 days, t) at his current club", bool(ok.all()),
          f"{(~ok).sum()} mismatches")


def check_registry(r: Report, t: pd.DataFrame, ps: pd.DataFrame, club: pd.DataFrame, ea: pd.DataFrame,
                   roles: pd.DataFrame) -> None:
    g = "registry"
    cols = {TRANSFERS: set(t.columns), PLAYER_SEASON: set(ps.columns), CLUB: set(club.columns), EAFC: set(ea.columns),
            ROLES: set(roles.columns)}
    missing = [c for c, f in ALL_FEATURES.items() if c not in cols[f.table]]
    r.add(g, "every registered feature exists in its table", not missing, ", ".join(missing))
    bad = sorted(set(ALL_FEATURES) & set(NOT_FEATURES))
    r.add(g, "no label, post-transfer or selection column is registered as a feature", not bad, ", ".join(bad))
    r.add(g, "every registered feature has a time window", all(f.window for f in ALL_FEATURES.values()))
    other = sorted((set(t.columns) | set(ps.columns) | set(club.columns) | set(ea.columns) | set(roles.columns))
                   - set(ALL_FEATURES) - set(NOT_FEATURES))
    r.add(g, "unregistered columns (identifiers etc.; not usable as inputs)", "INFO", ", ".join(other))


def report_selection(r: Report, funnel: pd.DataFrame) -> None:
    g = "selection rules"
    f = funnel.set_index("step")["total"]
    steps = list(f.index)

    def removed(word: str) -> str:
        i = next(k for k, s in enumerate(steps) if word in s)
        return f"removes {f.iloc[i - 1] - f.iloc[i]:,} transfers"

    r.add(g, "pass-through rule looks 60 days past the transfer; a selection rule, never a feature", "INFO",
          removed("pass-through"))
    r.add(g, "destination >= 10 league games in the label window; a selection rule", "INFO",
          removed("destination club covered"))
    r.add(g, "position is from the 2026 snapshot, not the transfer date", "WARN",
          "known limitation; no per-game positions in our tables")


def leakage_demo(t: pd.DataFrame, ps: pd.DataFrame, split: pd.DataFrame, vals: pd.DataFrame) -> pd.DataFrame:
    """Milestone 1's demo on the full data, scored on the validation season (never test)."""
    from sklearn.compose import make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    d = t.merge(ps, on=PS_KEY).merge(split[KEY + ["split"]], on=KEY)
    q = d[["player_id"]].assign(date=d.transfer_date + pd.Timedelta(days=365)).reset_index().sort_values("date")
    v = vals.dropna(subset=["date", "market_value_in_eur"]).sort_values("date")
    later = pd.merge_asof(q, v[["player_id", "date", "market_value_in_eur"]], on="date", by="player_id",
                          direction="backward").set_index("index").reindex(d.index)
    d["log_mv_1y_after"] = np.log1p(later.market_value_in_eur)
    tr, va = d[d.split == "train"], d[d.split == "val"]
    cat = ["position"]
    num = [c for c in F0 if c not in cat]
    rows = [{"model": "always predict the training mean",
             "val_mse": mean_squared_error(va.y, np.full(len(va), tr.y.mean()))}]
    for name, cols in [("linear regression, value at the transfer", num),
                       ("linear regression, value one year later (LEAK)",
                        [c if c != "log_mv" else "log_mv_1y_after" for c in num])]:
        prep = make_column_transformer(   # fitted on the training split only, inside the pipeline
            (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), cols),
            (OneHotEncoder(handle_unknown="ignore"), cat))
        m = make_pipeline(prep, LinearRegression()).fit(tr[cols + cat], tr.y)
        rows.append({"model": name, "val_mse": mean_squared_error(va.y, m.predict(va[cols + cat]))})
    return pd.DataFrame(rows)


def main(demo: bool = True) -> int:
    d = load()
    t, ps, tm = d["t"], d["ps"], d["tm"]
    la = league_apps(tm)
    r = Report()
    check_split(r, t, d["split"])
    check_duplicates(r, t, ps)
    check_season_features(r, t, ps, la)
    check_market_value(r, t, tm["player_valuations"])
    check_windows(r, t, la, tm)
    check_club_features(r, t, d["club"], la, tm)
    check_squad_at_t(r, t, d["club"], la, tm)
    check_eafc(r, t, d["ea"], d["ea_link"])
    check_roles(r, t, d["roles"])
    check_registry(r, t, ps, d["club"], d["ea"], d["roles"])
    report_selection(r, d["funnel"])
    if (OUT / SCOUTING).exists():     # built by src/pipelines/build_scouting_example.py (F5)
        check_scouting(r, load_scouting(), la, tm)

    table = r.table()
    with pd.option_context("display.max_colwidth", 90, "display.width", 250):
        print(table.to_string(index=False))
    table.to_csv(OUT / "leakage_checks.csv", index=False)
    n = table.status.value_counts().to_dict()
    print(f"\n{n.get('PASS', 0)} passed, {n.get('FAIL', 0)} failed "
          f"({n.get('INFO', 0)} info, {n.get('WARN', 0)} warnings). Saved {OUT / 'leakage_checks.csv'}")

    if demo:
        res = leakage_demo(t, ps, d["split"], tm["player_valuations"])
        res.to_csv(OUT / "leakage_demo.csv", index=False)
        print("\nLeakage demo (validation season 2021/22; test is not used):")
        print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return 1 if r.failed else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Leakage and split checks for the multi-season dataset (M2.4).")
    p.add_argument("--no-demo", action="store_true", help="skip the leakage demo")
    sys.exit(main(demo=not p.parse_args().no_demo))
