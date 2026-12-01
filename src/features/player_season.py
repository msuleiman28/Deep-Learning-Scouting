"""Transfermarkt player-season features (Plan.md, milestone 2, task M2.3: part of F0).

One row per (player_id, feature_season). ``feature_season`` is the season's start year, as in
Transfermarkt ``games.season`` (2017 = 2017/18).

Time window: every column uses the player's **league games** (``competition_type ==
"domestic_league"``, the same rule as the label, D2) in season S only, summed over every league and
club he played for in S, so a January mover still gets his whole season. **Cut at the transfer
date (D20):** for a player who moved in the window after S, only games dated before his transfer
count. Big-5 seasons often end after 15 May, and LaLiga 2019/20 resumed in June-July 2020, so
without the cut 3 transfers had 654 feature-season minutes played after their transfer. Each
player has at most one transfer per window (first move per player), so the cut-off is unique per
player-season.

Columns (source: Transfermarkt ``appearances`` joined to ``games``):
- ``fs_league_minutes``: league minutes played in S
- ``fs_apps``: league appearances with at least one minute played
- ``fs_minutes_per_app``: minutes / appearances. Stand-in for "starts" (D19): ``appearances`` has
  no starter/substitute flag; regular starters average ~80, impact substitutes ~25.
- ``fs_goals_p90``, ``fs_assists_p90``, ``fs_yellow_p90``: per 90 league minutes
- ``fs_red_cards``: league red cards (count; too rare for a per-90 rate)
- ``fs_last_game_date``: date of the last game counted, so the leakage checks (and the hand-in
  notebook) can assert it is before the transfer. An audit column, never a feature.

Per-90 rates are only meaningful with enough minutes; the population built by the pipeline has
>= 450 big-5 league minutes, the same threshold as the transfer funnel.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["fs_league_minutes", "fs_apps", "fs_minutes_per_app", "fs_goals_p90",
                   "fs_assists_p90", "fs_yellow_p90", "fs_red_cards"]


def season_appearances(games: pd.DataFrame, apps: pd.DataFrame, seasons,
                       cutoffs: pd.DataFrame | None = None) -> pd.DataFrame:
    """League appearances (>= 1 minute) in the given seasons, with ``season`` and ``game_date``.

    ``cutoffs`` (columns ``player_id``, ``feature_season``, ``cutoff``): for those player-seasons,
    only games dated strictly before ``cutoff`` (the transfer date) are kept.
    """
    g = games.loc[(games.competition_type == "domestic_league") & games.season.isin(list(seasons)),
                  ["game_id", "season", "date"]].rename(columns={"date": "game_date"})
    a = apps.loc[apps.minutes_played > 0,
                 ["game_id", "player_id", "minutes_played", "goals", "assists", "yellow_cards",
                  "red_cards"]].merge(g, on="game_id")
    if cutoffs is not None:
        c = cutoffs.rename(columns={"feature_season": "season"})
        a = a.merge(c[["player_id", "season", "cutoff"]], on=["player_id", "season"], how="left",
                    validate="many_to_one")
        a = a[a.cutoff.isna() | (a.game_date < a.cutoff)].drop(columns="cutoff")
    return a


def league_season_totals(games: pd.DataFrame, apps: pd.DataFrame, seasons,
                         cutoffs: pd.DataFrame | None = None) -> pd.DataFrame:
    """League totals per (player_id, feature_season) over every league the player played in."""
    a = season_appearances(games, apps, seasons, cutoffs)
    return (a.groupby(["player_id", "season"])
             .agg(minutes=("minutes_played", "sum"), apps=("game_id", "nunique"),
                  goals=("goals", "sum"), assists=("assists", "sum"),
                  yellow=("yellow_cards", "sum"), red=("red_cards", "sum"),
                  last_game=("game_date", "max"))
             .reset_index().rename(columns={"season": "feature_season"}))


def player_season_features(totals: pd.DataFrame) -> pd.DataFrame:
    """Turn league totals into the F0 player-season columns (FEATURE_COLUMNS)."""
    p90 = 90 / totals.minutes.where(totals.minutes > 0)
    return pd.DataFrame({
        "player_id": totals.player_id,
        "feature_season": totals.feature_season,
        "fs_league_minutes": totals.minutes,
        "fs_apps": totals.apps,
        "fs_minutes_per_app": totals.minutes / totals.apps.replace(0, np.nan),
        "fs_goals_p90": totals.goals * p90,
        "fs_assists_p90": totals.assists * p90,
        "fs_yellow_p90": totals.yellow * p90,
        "fs_red_cards": totals.red,
        "fs_last_game_date": totals.last_game.dt.date,   # audit column (M2.4), not a feature
    })
