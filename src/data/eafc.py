"""EA Sports FC player ratings: loading, matching to Transfermarkt, and player-season features
(Plan.md, milestone 2, task M2.8; decisions D11, D26).

Source: Kaggle stefanoleone992/ea-sports-fc-24-complete-player-dataset, version 4 (CC0), fetched by
``src.data.download_data.download_eafc``. ``player_id`` is the SoFIFA id. Version 4 has **one update
per game edition**, at launch in September (FIFA 15, 18 Sep 2014 ... FC 24, 22 Sep 2023).

Matching EA <-> Transfermarkt (D26):
- Pass 1: same date of birth and a name similarity >= PASS1_MIN (rapidfuzz token_set_ratio, against
  the EA long name and the short name without its initial), a clear winner (MARGIN points over the
  runner-up), each id used once. Same rule as milestone 1's Wyscout matching.
- Pass 2, for Transfermarkt players pass 1 couldn't link (mostly date-of-birth disagreements between
  the sources, e.g. day and month swapped): same birth year, a stricter name similarity >= PASS2_MIN,
  **and club agreement**: in at least one season, the EA club at that edition's launch matches the
  club he played most league minutes for (Transfermarkt). The club check rejects namesakes (a name
  score alone puts "Jonny Evans" at 100 against "Gareth Charles Evans"). Clear winner, ids unused.
- Audit: ``club_agreement`` reports, per pass, how often the EA club matches his Transfermarkt club.
  The Reep register was meant for a precision check, but its ``key_sofifa`` column is not the
  SoFIFA player id (Messi 229397 vs the real 158023), so it isn't used (D26).

Features for (player_id, feature_season S): the player's EA row from the **latest update dated on
or before 15 May S+1** (the start of the window after S; Plan.md section 4), i.e. the launch
ratings of September S. Ratings are standardised within each game edition (EA's scale drifts
between editions), using every EA player of that edition: no labels involved, and each edition's
ratings were public at its launch.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from unidecode import unidecode

PASS1_MIN, PASS2_MIN, MARGIN, CLUB_MIN = 80, 90, 5, 70
EAFC_CSV_BYTES = 96_336_675

OUTFIELD = [  # the 29 detailed outfield attributes (Plan.md section 6, item 6)
    "attacking_crossing", "attacking_finishing", "attacking_heading_accuracy", "attacking_short_passing",
    "attacking_volleys", "skill_dribbling", "skill_curve", "skill_fk_accuracy", "skill_long_passing",
    "skill_ball_control", "movement_acceleration", "movement_sprint_speed", "movement_agility",
    "movement_reactions", "movement_balance", "power_shot_power", "power_jumping", "power_stamina",
    "power_strength", "power_long_shots", "mentality_aggression", "mentality_interceptions",
    "mentality_positioning", "mentality_vision", "mentality_penalties", "mentality_composure",
    "defending_marking_awareness", "defending_standing_tackle", "defending_sliding_tackle",
]
GOALKEEPING = ["goalkeeping_diving", "goalkeeping_handling", "goalkeeping_kicking",
               "goalkeeping_positioning", "goalkeeping_reflexes", "goalkeeping_speed"]
RATINGS = OUTFIELD + GOALKEEPING + ["overall", "potential"]           # standardised per edition
OTHER = ["height_cm", "weight_kg", "weak_foot"]                        # kept as they are
WORK_RATE = {"Low": 0, "Medium": 1, "High": 2}
FEATURE_COLUMNS = ["ea_" + c for c in RATINGS + OTHER] + ["ea_work_rate_att", "ea_work_rate_def", "ea_available"]

ID_COLUMNS = ["player_id", "fifa_version", "fifa_update", "update_as_of", "short_name", "long_name", "dob",
              "club_name", "league_name", "work_rate", "player_positions"]


def load_eafc(ea_dir: str | Path) -> pd.DataFrame:
    """The EA rows we use (one per player and edition), from the zip or the unzipped csv."""
    ea_dir = Path(ea_dir)
    cols = ID_COLUMNS + RATINGS + OTHER
    dtypes = {c: "float32" for c in RATINGS + OTHER}
    csv = ea_dir / "male_players.csv"
    if csv.exists():
        if csv.stat().st_size != EAFC_CSV_BYTES:
            raise ValueError(f"{csv} is not Kaggle version 4 ({EAFC_CSV_BYTES:,} bytes)")
        ea = pd.read_csv(csv, usecols=cols, dtype=dtypes)
    else:
        with zipfile.ZipFile(ea_dir / "male_players.csv.zip") as z, z.open("male_players.csv") as fh:
            ea = pd.read_csv(fh, usecols=cols, dtype=dtypes)
    ea["update_as_of"] = pd.to_datetime(ea["update_as_of"])
    ea["dob"] = pd.to_datetime(ea["dob"], errors="coerce").dt.normalize()
    return ea.rename(columns={"player_id": "ea_player_id"})


def _norm(s) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", unidecode(str(s)).lower())).strip()


def _name_score(tm_name: str, long_name: str, short_name: str) -> float:
    short = re.sub(r"^\w+\.\s*", "", str(short_name))
    return max(fuzz.token_set_ratio(_norm(tm_name), _norm(long_name)), fuzz.token_set_ratio(_norm(tm_name), _norm(short)))


def _best_unique(c: pd.DataFrame, used_ea: set = frozenset()) -> pd.DataFrame:
    """Each Transfermarkt player's best candidate if it beats the runner-up by MARGIN; then each EA id once."""
    c = c[~c.ea_player_id.isin(used_ea)].sort_values(["player_id", "score"], ascending=[True, False]).copy()
    c["rk"] = c.groupby("player_id").cumcount()
    best = c[c.rk == 0].set_index("player_id")
    second = c[c.rk == 1].set_index("player_id").score.reindex(best.index).fillna(0)
    best = best[best.score - second >= MARGIN].reset_index()
    return best.sort_values("score", ascending=False).drop_duplicates("ea_player_id")[["player_id", "ea_player_id", "score"]]


def main_clubs(games: pd.DataFrame, apps: pd.DataFrame, player_ids) -> pd.DataFrame:
    """(player_id, season, club_id): the club each player played most league minutes for, per season."""
    g = games.loc[games.competition_type == "domestic_league", ["game_id", "season"]]
    a = apps.loc[apps.player_id.isin(set(player_ids)), ["game_id", "player_id", "player_club_id", "minutes_played"]].merge(g, on="game_id")
    m = a.groupby(["player_id", "season", "player_club_id"]).minutes_played.sum().reset_index()
    m = m.sort_values("minutes_played").groupby(["player_id", "season"]).tail(1)
    return m.rename(columns={"player_club_id": "club_id"})[["player_id", "season", "club_id"]]


def club_names(clubs: pd.DataFrame, transfers: pd.DataFrame) -> dict[int, set[str]]:
    """Every name Transfermarkt uses for each club (clubs.csv and the shorter names in transfers.csv)."""
    names: dict[int, set[str]] = {}
    for col_id, col_name, df in [("club_id", "name", clubs), ("from_club_id", "from_club_name", transfers),
                                 ("to_club_id", "to_club_name", transfers)]:
        for cid, nm in df[[col_id, col_name]].dropna().drop_duplicates().itertuples(index=False):
            names.setdefault(int(cid), set()).add(nm)
    return names


def _clubs_agree(tm_names: set[str], ea_club) -> bool:
    from src.features.club_context import _name_score as club_score
    return max([club_score(n, str(ea_club)) for n in tm_names] + [0]) >= CLUB_MIN


def _ea_season_clubs(ea: pd.DataFrame) -> pd.DataFrame:
    """(ea_player_id, season, club_name): the EA club at each edition's launch; FIFA 18 -> 2017/18."""
    return ea.assign(season=(ea.fifa_version + 1999).astype(int))[["ea_player_id", "season", "club_name"]]


def match_eafc(ea: pd.DataFrame, tm_players: pd.DataFrame, player_ids, mains: pd.DataFrame,
               names: dict[int, set[str]]) -> pd.DataFrame:
    """Link table: player_id (Transfermarkt), ea_player_id, score, method in {dob_name, birth_year_name_club}.

    ``tm_players`` needs player_id, name, dob; ``mains`` is ``main_clubs(...)``; ``names`` is ``club_names(...)``.
    """
    tm = tm_players[tm_players.player_id.isin(set(player_ids))][["player_id", "name", "dob"]].dropna(subset=["dob"])
    eap = (ea.sort_values("fifa_version").groupby("ea_player_id")
             .agg(long_name=("long_name", "last"), short_name=("short_name", "last"), dob=("dob", "first"))
             .reset_index())

    c = tm.merge(eap, on="dob")
    c["score"] = [_name_score(a, l, s) for a, l, s in zip(c.name, c.long_name, c.short_name)]
    pass1 = _best_unique(c[c.score >= PASS1_MIN]).assign(method="dob_name")

    # pass 2: same birth year, stricter name score, and the club check
    left = tm[~tm.player_id.isin(set(pass1.player_id))].assign(year=lambda d: d.dob.dt.year)
    free = eap[~eap.ea_player_id.isin(set(pass1.ea_player_id))].assign(year=lambda d: d.dob.dt.year)
    c2 = left.merge(free, on="year", suffixes=("", "_ea"))
    c2["score"] = [_name_score(a, l, s) for a, l, s in zip(c2.name, c2.long_name, c2.short_name)]
    c2 = c2[c2.score >= PASS2_MIN]
    clubs = c2[["player_id", "ea_player_id"]].merge(mains, on="player_id").merge(
        _ea_season_clubs(ea), on=["ea_player_id", "season"])
    clubs["agree"] = [_clubs_agree(names.get(int(cid), set()), ec) for cid, ec in zip(clubs.club_id, clubs.club_name)]
    ok = clubs[clubs.agree][["player_id", "ea_player_id"]].drop_duplicates()
    pass2 = _best_unique(c2.merge(ok, on=["player_id", "ea_player_id"])).assign(method="birth_year_name_club")

    link = pd.concat([pass1, pass2], ignore_index=True)
    assert not link.player_id.duplicated().any() and not link.ea_player_id.duplicated().any()
    return link


def club_agreement(link: pd.DataFrame, ea: pd.DataFrame, mains: pd.DataFrame, names: dict[int, set[str]]) -> pd.DataFrame:
    """Per link method: share of (player, season) pairs where the EA club at launch matches his
    Transfermarkt main club that season. Disagreements are mostly loans, moves around the September
    snapshot, or club aliases the name matcher misses; a wrong link would disagree every season."""
    m = link.merge(mains, on="player_id").merge(_ea_season_clubs(ea), on=["ea_player_id", "season"])
    m["agree"] = [_clubs_agree(names.get(int(cid), set()), ec) for cid, ec in zip(m.club_id, m.club_name)]
    per_player = m.groupby(["method", "player_id"]).agree.max()
    return pd.DataFrame({"player-seasons": m.groupby("method").size(),
                         "club agrees (player-seasons)": m.groupby("method").agree.mean(),
                         "players never agreeing": (~per_player).groupby("method").sum()})


def season_features(ea: pd.DataFrame, link: pd.DataFrame, player_seasons: pd.DataFrame) -> pd.DataFrame:
    """EA features per (player_id, feature_season): latest update dated on or before 15 May S+1.

    Returns FEATURE_COLUMNS plus audit columns ``ea_player_id``, ``ea_update_date``, ``ea_fifa_version``.
    """
    ea = ea.copy()
    for c in RATINGS:   # standardise within each edition, over all its players
        g = ea.groupby("fifa_version")[c]
        ea[c] = (ea[c] - g.transform("mean")) / g.transform("std")
    wr = ea.work_rate.fillna("").str.split("/", expand=True).reindex(columns=[0, 1])
    ea["work_rate_att"], ea["work_rate_def"] = wr[0].map(WORK_RATE), wr[1].map(WORK_RATE)

    ps = player_seasons[["player_id", "feature_season"]].drop_duplicates().merge(link[["player_id", "ea_player_id"]],
                                                                                 on="player_id", how="left")
    ps["cutoff"] = pd.to_datetime((ps.feature_season + 1).astype(str) + "-05-15")
    rows = ps.dropna(subset=["ea_player_id"]).astype({"ea_player_id": int}).merge(ea, on="ea_player_id")
    rows = rows[rows.update_as_of <= rows.cutoff].sort_values("update_as_of")
    rows = rows.groupby(["player_id", "feature_season"]).tail(1)

    out = ps[["player_id", "feature_season"]].merge(rows, on=["player_id", "feature_season"], how="left")
    feats = pd.DataFrame({"player_id": out.player_id, "feature_season": out.feature_season})
    for c in RATINGS + OTHER + ["work_rate_att", "work_rate_def"]:
        feats["ea_" + c] = out[c].values
    feats["ea_available"] = out.update_as_of.notna().astype(int).values
    feats["ea_player_id"] = out.ea_player_id.values
    feats["ea_update_date"] = out.update_as_of.values
    feats["ea_fifa_version"] = out.fifa_version.values
    return feats
