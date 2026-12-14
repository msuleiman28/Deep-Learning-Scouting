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
CLUB = "transfer_club_features.csv"
EAFC = "player_season_eafc.csv"
ROLES = "transfer_role_features.csv"

# F0, the player-only features (Plan.md, milestone 2 definitions; D19, D20).
F0: dict[str, Feature] = {
    "prev_share_tm": Feature(TRANSFERS, "league minutes share at the selling club in [t - 365 days, t)"),
    "age": Feature(TRANSFERS, "age at t (date of birth is static)"),
    "log_mv": Feature(TRANSFERS, "latest valuation dated on or before t - 7 days"),
    "position": Feature(TRANSFERS, "broad position in the 2026 snapshot: static, known limitation"),
    "fs_league_minutes": Feature(PLAYER_SEASON, "league games of season S dated before t"),
    "fs_apps": Feature(PLAYER_SEASON, "league games of season S dated before t"),
    "fs_minutes_per_app": Feature(PLAYER_SEASON, "league games of season S dated before t"),
    "fs_goals_p90": Feature(PLAYER_SEASON, "league games of season S dated before t"),
    "fs_assists_p90": Feature(PLAYER_SEASON, "league games of season S dated before t"),
    "fs_yellow_p90": Feature(PLAYER_SEASON, "league games of season S dated before t"),
    "fs_red_cards": Feature(PLAYER_SEASON, "league games of season S dated before t"),
}

# Rule-based flags on the transfer date, known at t (D9, D18). subs_flag is experiment E5.
FLAGS: dict[str, Feature] = {
    "covid_label": Feature(TRANSFERS, "rule on S: label falls in the 2019/20 or 2020/21 season"),
    "subs_flag": Feature(TRANSFERS, "rule on S: window opens in 2021 or later"),
}

# Context known at t: each club's league that season, from the season's fixtures.
CONTEXT: dict[str, Feature] = {
    "from_league": Feature(TRANSFERS, "selling club's league in season S"),
    "dest_league": Feature(TRANSFERS, "destination club's league in season S+1 (fixtures known at t)"),
}

# Club and player-team fit features (M2.9, experiment E3); src/features/club_features.py.
CLUB_FEATURES: dict[str, Feature] = {
    "to_elo": Feature(CLUB, "destination's ClubElo rating, latest snapshot on or before t - 1 day"),
    "from_elo": Feature(CLUB, "selling club's ClubElo rating, latest snapshot on or before t - 1 day"),
    "elo_step": Feature(CLUB, "to_elo - from_elo"),
    "dest_pos_fte": Feature(CLUB, "destination's league minutes in his position, games of season S before t"),
    "dest_pos_mv_rank": Feature(CLUB, "his value rank among the destination's regulars in his position; values on or before t - 7 days"),
    "mv_vs_dest_squad": Feature(CLUB, "his log value minus the destination regulars' median; values on or before t - 7 days"),
}

# The squad at the transfer date (D30, experiment E7); src/features/club_features.py. E3's three squad
# features after removing the incumbents who had left the destination before t: a move away from it
# dated after their last league game for it in S and strictly before t (Transfermarkt transfers).
SQUAD_AT_T: dict[str, Feature] = {
    "dest_pos_fte_at_t": Feature(CLUB, "as dest_pos_fte, without incumbents who left the destination before t"),
    "dest_pos_mv_rank_at_t": Feature(CLUB, "as dest_pos_mv_rank, without incumbents who left before t; values on or before t - 7 days"),
    "mv_vs_dest_squad_at_t": Feature(CLUB, "as mv_vs_dest_squad, without incumbents who left before t; values on or before t - 7 days"),
}

# EA FC ratings (M2.8, experiment E4); src/data/eafc.py. Version 4 has one update per edition, so
# season S uses the launch ratings of September S: on or before 15 May S+1, about a season staler
# than the Transfermarkt features. Ratings standardised within each edition.
from src.data.eafc import FEATURE_COLUMNS as _EA_COLUMNS   # noqa: E402

EA_FEATURES: dict[str, Feature] = {
    c: Feature(EAFC, "EA launch ratings of season S (update dated on or before 15 May S+1)" if c != "ea_available"
               else "1 if the player is linked to EA and has a rating for season S")
    for c in _EA_COLUMNS
}

# Role-level competition (D29, experiment E6); src/features/eafc_roles.py. Roles are clusters of the EA
# launch ratings of season S; squad games of season S before t; values on or before t - 7 days.
ROLE_FEATURES: dict[str, Feature] = {
    "role": Feature(ROLES, "his role in season S (EA ratings of September S, on or before 15 May S+1)"),
    "dest_role_fte": Feature(ROLES, "destination's league minutes in his role, games of season S before t"),
    "dest_role_mv_rank": Feature(ROLES, "his value rank among the destination's regulars in his role; values on or before t - 7 days"),
}

ALL_FEATURES: dict[str, Feature] = {**F0, **FLAGS, **CONTEXT, **CLUB_FEATURES, **SQUAD_AT_T, **EA_FEATURES,
                                   **ROLE_FEATURES}

# Never model inputs: the label, post-transfer information, selection rules and audit columns.
NOT_FEATURES = {
    "y": "the label: league minutes share in [t, t + 365 days)",
    "dest_games": "destination league games in the label window (selection rule)",
    "transfer_fee": "recorded at the move",
    "market_value_in_eur": "transfers table: value recorded at the move",
    "loan_return": "selection rule",
    "pass_through": "selection rule; uses the 60 days after t",
    "mv_date": "audit column for log_mv",
    "fs_last_game_date": "audit column for the season features",
    "to_elo_date": "audit column: ClubElo snapshot behind to_elo",
    "from_elo_date": "audit column: ClubElo snapshot behind from_elo",
    "dest_last_game_date": "audit column: last destination game counted in the squad features",
    "dest_mv_last_date": "audit column: latest incumbent valuation used",
    "dest_n_departed": "audit column: incumbents removed from the squad at t (left before t)",
    "dest_last_departure_date": "audit column: latest departure used for the squad at t (always before t)",
    "dest_n_moved_elsewhere": "audit column: incumbents kept although recorded moving between two other clubs before t",
    "ea_update_date": "audit column: date of the EA update behind the EA features",
    "ea_player_id": "identifier: EA (SoFIFA) player id",
    "ea_fifa_version": "audit column: EA game edition used",
    "role_ea_update": "audit column: date of the EA update behind his role",
    "dest_role_last_game": "audit column: last destination game counted in the role features",
    "dest_role_mv_last_date": "audit column: latest valuation of the destination's players in his role",
    "split": "train / val / test assignment",
    "actual_move_date": "scouting example (F5): the candidate's real move after t; shown after the ranking only",
    "actual_to_club_id": "scouting example (F5): where he really went",
    "actual_to_club_name": "scouting example (F5): where he really went",
    "actual_y": "scouting example (F5): his real label, if the move is one of our validation transfers",
}
