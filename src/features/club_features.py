"""Club and player-team fit features per transfer (Plan.md, milestone 2, task M2.9; experiment E3).

One row per transfer (key ``player_id, transfer_date, to_club_id``): the destination-side features
depend on the player (his position, his market value) and on the transfer date, so they can't live
in a club-season table.

Time windows, relative to the transfer date t and the feature season S:
- ``to_elo``, ``from_elo``: ClubElo rating of each club from the latest snapshot dated on or before
  t - 1 day; ``elo_step`` = to - from (positive = a step up). Clubs ClubElo doesn't cover, or that
  the name matching can't link with confidence, get NaN (``club_context.match_clubs_to_elo``).
- Squad: the destination's league games of season S dated before t (as D20 for the player's own
  features) and the players who played in them, excluding the transferred player.
  - ``dest_pos_fte``: league minutes of the destination's other players in his broad position /
    (90 x the destination's league games): roughly how many full-time players it had there.
  - ``dest_pos_mv_rank``: share of the destination's regulars (>= REGULAR_MINUTES league minutes)
    in his position whose market value is below his (ties count half). 1 = more valuable than all.
  - ``mv_vs_dest_squad``: his log market value minus the median log market value of all the
    destination's regulars.
  Market values, his and the incumbents', are the latest valuations dated on or before t - 7 days
  (D19).

Squad at the transfer date (experiment E7, D30): the same three features recomputed as
``dest_pos_fte_at_t``, ``dest_pos_mv_rank_at_t`` and ``mv_vs_dest_squad_at_t`` after removing the
incumbents who had already left. An incumbent is removed when his latest Transfermarkt move to or
from the destination dated **strictly before t** is a move away from it, dated after his last league
game for it in season S. A player who left and came back before t is kept (his latest move is the
return); loan returns count as departures; departures dated on or after t are not known at t and
are kept. The number of games in the denominator of the FTE is unchanged.

Known limitations: positions are the 2026 snapshot (Plan.md section 9); new arrivals before t don't
count as competition; a departure Transfermarkt doesn't record (e.g. a loanee whose next recorded
move is from his parent club to a third club) is missed, and counted in ``dest_n_moved_elsewhere``.

Audit columns (never features): ``to_elo_date``, ``from_elo_date`` (snapshot used),
``dest_last_game_date`` (last squad game counted), ``dest_mv_last_date`` (latest incumbent
valuation used), ``dest_n_departed`` (incumbents removed for E7), ``dest_last_departure_date``
(latest departure used, always < t), ``dest_n_moved_elsewhere`` (incumbents kept although
Transfermarkt records a move between two other clubs after their last game for the destination and
before t).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["player_id", "transfer_date", "to_club_id"]
REGULAR_MINUTES = 450      # same threshold as the transfer funnel
MV_LAG_DAYS = 7            # D19
SQUAD_COLUMNS = ["dest_pos_fte", "dest_pos_mv_rank", "mv_vs_dest_squad"]
AT_T_COLUMNS = [c + "_at_t" for c in SQUAD_COLUMNS]       # E7, D30
FEATURE_COLUMNS = ["to_elo", "from_elo", "elo_step"] + SQUAD_COLUMNS + AT_T_COLUMNS
AUDIT_COLUMNS = ["to_elo_date", "from_elo_date", "dest_last_game_date", "dest_mv_last_date",
                 "dest_n_departed", "dest_last_departure_date", "dest_n_moved_elsewhere"]


def elo_with_date(club_ids: pd.Series, dates: pd.Series, elo: pd.DataFrame, link: pd.DataFrame) -> pd.DataFrame:
    """Elo and snapshot date for each club, latest snapshot on or before date - 1 day (NaN if unlinked)."""
    ok = link[link["method"].isin(["fuzzy", "override"])]
    club_to_elo = dict(zip(ok["club_id"], ok["elo_club"]))
    q = pd.DataFrame({"elo_club": club_ids.map(lambda c: club_to_elo.get(int(c)) if pd.notna(c) else None),
                      "date": dates - pd.Timedelta(days=1)}, index=club_ids.index).reset_index()
    has = q["elo_club"].notna()
    e = elo[["date", "club", "elo"]].rename(columns={"club": "elo_club"}).assign(snapshot=lambda d: d["date"])
    m = pd.merge_asof(q[has].sort_values("date"), e, on="date", by="elo_club", direction="backward")
    return m.set_index("index")[["elo", "snapshot"]].reindex(club_ids.index)


def latest_value(player_ids: pd.Series, dates: pd.Series, vals: pd.DataFrame) -> pd.DataFrame:
    """log1p market value and its date: latest valuation dated on or before date - MV_LAG_DAYS."""
    q = pd.DataFrame({"player_id": np.asarray(player_ids),
                      "date": pd.DatetimeIndex(dates) - pd.Timedelta(days=MV_LAG_DAYS)}).reset_index()
    v = vals[["player_id", "date", "market_value_in_eur"]].dropna().assign(mv_date=lambda d: d["date"])
    m = pd.merge_asof(q.sort_values("date"), v.sort_values("date"), on="date", by="player_id", direction="backward")
    m = m.set_index("index").sort_index()
    return pd.DataFrame({"log_mv": np.log1p(m["market_value_in_eur"]).values, "mv_date": m["mv_date"].values},
                        index=player_ids.index)


def departures(squad: pd.DataFrame, t: pd.DataFrame, moves: pd.DataFrame) -> pd.DataFrame:
    """Flag the incumbents who had left the destination before t (E7, rule in the module docstring).

    ``squad`` has one row per (transfer ``index``, incumbent ``player_id``) with ``last_game``, his
    last league game for the destination counted. Returns ``departed`` (bool), ``departure_date``
    (NaT unless departed) and ``moved_elsewhere`` (bool), aligned with ``squad``.
    """
    q = pd.DataFrame({"row": np.arange(len(squad)), "player_id": squad.player_id.values,
                      "last_game": squad.last_game.values,
                      "t": t.transfer_date.values[squad["index"].values],
                      "dest": t.to_club_id.values[squad["index"].values]})
    mv = moves.loc[moves.from_club_id != moves.to_club_id, ["player_id", "transfer_date", "from_club_id", "to_club_id"]]
    m = q.merge(mv, on="player_id")
    m = m[(m.transfer_date < m.t) & (m.transfer_date > m.last_game)]      # after his last game, strictly before t
    involves = (m.from_club_id == m.dest) | (m.to_club_id == m.dest)
    # latest move to or from the destination; on a tie the arrival sorts last and wins (he is back)
    d = m[involves].assign(arrival=lambda x: x.to_club_id == x.dest).sort_values(["transfer_date", "arrival"])
    latest = d.groupby("row").tail(1).set_index("row")
    left = latest.from_club_id == latest.dest
    departed = left.reindex(q.row, fill_value=False).to_numpy(bool)
    dep_date = latest.transfer_date.where(left).reindex(q.row).to_numpy()
    elsewhere = q.row.isin(m.loc[~involves, "row"]).to_numpy() & ~departed
    return pd.DataFrame({"departed": departed, "departure_date": dep_date, "moved_elsewhere": elsewhere},
                        index=squad.index)


def fit_features(squad: pd.DataFrame, t: pd.DataFrame, n_games: pd.Series, vals: pd.DataFrame) -> pd.DataFrame:
    """The three squad features for the incumbents in ``squad`` (one row per transfer index and player)."""
    pos_minutes = squad[squad.same_pos].groupby("index").minutes.sum().reindex(t.index).fillna(0)
    fte = (pos_minutes / (90 * n_games)).where(n_games > 0)
    # regulars and their market values on t - 7 days
    reg = squad[squad.minutes >= REGULAR_MINUTES].reset_index(drop=True)
    mv = latest_value(reg.player_id, t.transfer_date.values[reg["index"].values], vals)
    reg = pd.concat([reg, mv], axis=1)
    reg["his_mv"] = t.log_mv.values[reg["index"].values]
    same = reg[reg.same_pos & reg.log_mv.notna()]
    below = (same.log_mv < same.his_mv) + 0.5 * (same.log_mv == same.his_mv)
    rank = below.groupby(same["index"]).mean().reindex(t.index).where(t.log_mv.notna())
    squad_median = reg.groupby("index").log_mv.median().reindex(t.index)
    return pd.DataFrame({"dest_pos_fte": fte.values, "dest_pos_mv_rank": rank.values,
                         "mv_vs_dest_squad": (t.log_mv - squad_median).values,
                         "mv_last_date": reg.groupby("index").mv_date.max().reindex(t.index).values}, index=t.index)


def squad_features(t: pd.DataFrame, games: pd.DataFrame, apps: pd.DataFrame, positions: pd.Series,
                   vals: pd.DataFrame, moves: pd.DataFrame) -> pd.DataFrame:
    """Destination squad depth and fit features per transfer (columns described in the module docstring).

    ``t`` needs KEY, ``feature_season``, ``position`` and ``log_mv`` (the player's own value, D19).
    ``moves`` is the Transfermarkt transfers table (for E7's departures).
    """
    t = t.reset_index(drop=True)
    g = games.loc[games.competition_type == "domestic_league", ["game_id", "season", "date", "home_club_id", "away_club_id"]]
    # the destination's league games in S before t
    club_games = pd.concat([g[["game_id", "season", "date", "home_club_id"]].rename(columns={"home_club_id": "club_id"}),
                            g[["game_id", "season", "date", "away_club_id"]].rename(columns={"away_club_id": "club_id"})])
    tg = t[["to_club_id", "feature_season", "transfer_date"]].reset_index().merge(
        club_games, left_on=["to_club_id", "feature_season"], right_on=["club_id", "season"])
    tg = tg[tg.date < tg.transfer_date]
    n_games = tg.groupby("index").game_id.nunique().reindex(t.index)
    last_game = tg.groupby("index").date.max().reindex(t.index)

    # the destination's players in those games (minutes > 0), excluding the transferred player
    a = apps.loc[apps.minutes_played > 0, ["game_id", "player_id", "player_club_id", "minutes_played"]]
    ta = tg[["index", "game_id", "date", "to_club_id"]].merge(a, left_on=["game_id", "to_club_id"],
                                                              right_on=["game_id", "player_club_id"])
    ta = ta[ta.player_id.values != t.player_id.values[ta["index"].values]]
    squad = (ta.groupby(["index", "player_id"]).agg(minutes=("minutes_played", "sum"), last_game=("date", "max"))
             .reset_index())
    squad["position"] = squad.player_id.map(positions).fillna("Unknown")
    squad["same_pos"] = squad.position.values == t.position.values[squad["index"].values]

    season = fit_features(squad, t, n_games, vals)              # E3: season S's squad
    dep = departures(squad, t, moves)
    at_t = fit_features(squad[~dep.departed], t, n_games, vals)  # E7: without those who had left before t

    out = t[KEY].copy()
    out[SQUAD_COLUMNS] = season[SQUAD_COLUMNS].values
    out[AT_T_COLUMNS] = at_t[SQUAD_COLUMNS].values
    out["dest_last_game_date"] = last_game.values
    out["dest_mv_last_date"] = season.mv_last_date.values
    out["dest_n_departed"] = dep.departed.groupby(squad["index"]).sum().reindex(t.index).where(n_games > 0).values
    out["dest_last_departure_date"] = dep.departure_date.groupby(squad["index"]).max().reindex(t.index).values
    out["dest_n_moved_elsewhere"] = dep.moved_elsewhere.groupby(squad["index"]).sum().reindex(t.index).where(n_games > 0).values
    return out


def club_features(t: pd.DataFrame, tm: dict[str, pd.DataFrame], elo: pd.DataFrame, link: pd.DataFrame) -> pd.DataFrame:
    """All club and fit features (FEATURE_COLUMNS + AUDIT_COLUMNS) for the transfers in ``t``."""
    t = t.reset_index(drop=True)
    to_e = elo_with_date(t.to_club_id, t.transfer_date, elo, link)
    from_e = elo_with_date(t.from_club_id, t.transfer_date, elo, link)
    positions = tm["players"].set_index("player_id")["position"]
    out = squad_features(t, tm["games"], tm["appearances"], positions, tm["player_valuations"],
                         tm["transfers"])
    out["to_elo"], out["to_elo_date"] = to_e["elo"].values, to_e["snapshot"].values
    out["from_elo"], out["from_elo_date"] = from_e["elo"].values, from_e["snapshot"].values
    out["elo_step"] = out.to_elo - out.from_elo
    return out[KEY + FEATURE_COLUMNS + AUDIT_COLUMNS]
