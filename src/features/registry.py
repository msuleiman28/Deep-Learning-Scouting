"""The allowed model inputs for the multi-season models (Plan.md, milestone 2, task M2.4).

Every column a model may use is listed here with its source table and time window. Models and the
hand-in export take their inputs from these lists only, and ``src/pipelines/check_leakage.py``
verifies the windows against the raw data. To add a feature: register it here with its window,
add a check if the window is new, and re-run the checks.

Time windows are relative to the transfer date t and the feature season S (the season before the
window that opens on 15 May S+1).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Feature:
    table: str    # file in data/processed/ the column lives in
    window: str   # what information it uses, relative to the transfer


TRANSFERS = "transfers_multiseason.csv"
PLAYER_SEASON = "player_season_features.csv"

# F0, the player-only features (Plan.md, milestone 2 definitions; D19, D20).
F0: dict[str, Feature] = {
    "prev_share_tm": Feature(TRANSFERS, "league minutes share at the selling club in [t - 365 days, t)"),
    "age": Feature(TRANSFERS, "age at t (date of birth is static)"),
    "log_mv": Feature(TRANSFERS, "latest valuation dated on or before t - 7 days (D19)"),
    "position": Feature(TRANSFERS, "broad position in the 2026 snapshot: static, known limitation"),
    "fs_league_minutes": Feature(PLAYER_SEASON, "league games of season S dated before t (D20)"),
    "fs_apps": Feature(PLAYER_SEASON, "league games of season S dated before t (D20)"),
    "fs_minutes_per_app": Feature(PLAYER_SEASON, "league games of season S dated before t (D20)"),
    "fs_goals_p90": Feature(PLAYER_SEASON, "league games of season S dated before t (D20)"),
    "fs_assists_p90": Feature(PLAYER_SEASON, "league games of season S dated before t (D20)"),
    "fs_yellow_p90": Feature(PLAYER_SEASON, "league games of season S dated before t (D20)"),
    "fs_red_cards": Feature(PLAYER_SEASON, "league games of season S dated before t (D20)"),
}

# Rule-based flags on the transfer date, known at t (D9, D18). subs_flag is experiment E5.
FLAGS: dict[str, Feature] = {
    "covid_label": Feature(TRANSFERS, "rule on S: label falls in the 2019/20 or 2020/21 season (D9)"),
    "subs_flag": Feature(TRANSFERS, "rule on S: window opens in 2021 or later (D18)"),
}

# Context known at t: each club's league that season, from the season's fixtures.
CONTEXT: dict[str, Feature] = {
    "from_league": Feature(TRANSFERS, "selling club's league in season S"),
    "dest_league": Feature(TRANSFERS, "destination club's league in season S+1 (fixtures known at t)"),
}

ALL_FEATURES: dict[str, Feature] = {**F0, **FLAGS, **CONTEXT}

# Never model inputs: the label, post-transfer information, selection rules and audit columns.
NOT_FEATURES = {
    "y": "the label: league minutes share in [t, t + 365 days)",
    "dest_games": "destination league games in the label window (selection rule)",
    "transfer_fee": "recorded at the move",
    "market_value_in_eur": "transfers table: value recorded at the move",
    "loan_return": "selection rule",
    "pass_through": "selection rule; uses the 60 days after t (D16)",
    "mv_date": "audit column for log_mv",
    "fs_last_game_date": "audit column for the season features",
    "split": "train / val / test assignment",
}
