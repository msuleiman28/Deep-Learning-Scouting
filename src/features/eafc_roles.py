"""Player roles from EA FC ratings, every season (Plan.md, milestone 2; decision D29; experiment E6).

Milestone 1 clustered player roles from Wyscout events, which exist for 2017/18 only. Here roles
come from EA FC's 29 outfield attributes, available for every feature season, so every player of a
destination squad can get a role. Method, following milestone 1 (section 5, D14):

- **Population:** every player-season with >= REGULAR_MINUTES league minutes (any league tracked by
  Transfermarkt) whose player is linked to EA, using the EA row of season S (launch ratings of
  September S, dated before the window opens on 15 May S+1).
- **Broad position per season** from EA's first listed position (``BROAD``), not from Transfermarkt's
  2026 snapshot. Goalkeepers form one role.
- **Style, not level:** attributes are standardised within each edition, then within the position,
  then each player's own mean is subtracted (his *profile shape*). Without that last step k-means
  sorts players by quality: in a first try, Messi, Kane, Lewandowski and Salah all fell in one
  forward cluster, and Van Dijk shared one with Marcelo.
- **k-means per position** (seed 42, 20 starts), **fitted on the training seasons only**
  (2014/15 - 2020/21); validation and test player-seasons are assigned to the nearest centre.
- **k per position (ROLE_K):** chosen from bootstrap stability (adjusted Rand index) and whether the
  clusters can be named, as in milestone 1; ``k_selection`` reproduces the table.
- **Names** come from anchor players (ROLE_ANCHORS), since k-means numbers clusters arbitrarily.

Role-level competition features per transfer (``role_squad_features``), the role versions of
``club_features``: the destination's league games of season S before the transfer, its regulars
and their roles in season S, values on or before t - 7 days (D19).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from src.data.eafc import MARGIN, OUTFIELD, PASS1_MIN, _best_unique, _name_score
from src.features.club_features import KEY, MV_LAG_DAYS, REGULAR_MINUTES, latest_value

SEED = 42
TRAIN_SEASONS = range(2014, 2021)
BROAD = {**{p: "GK" for p in ["GK"]},
         **{p: "DF" for p in ["CB", "LB", "RB", "LWB", "RWB"]},
         **{p: "MF" for p in ["CDM", "CM", "CAM", "LM", "RM"]},
         **{p: "FW" for p in ["ST", "CF", "LW", "RW"]}}
ROLE_K = {"DF": 5, "MF": 6, "FW": 4}
# role name -> (Transfermarkt player name, feature season) of an anchor player in that role
ROLE_ANCHORS: dict[str, dict[str, tuple[str, int]]] = {   # chosen 2026-12-01 (D29), 2017/18 anchors
    "DF": {"Overlapping full-back": ("Jordi Alba", 2017),         # pace, crossing, dribbling
           "Playmaking full-back": ("David Alaba", 2017),          # passing range, curve, long shots
           "Ball-playing centre-back": ("Mats Hummels", 2017),
           "Defensive centre-back": ("Sergio Ramos", 2017),        # tackling, marking, interceptions
           "Aerial centre-back": ("Kurt Zouma", 2017)},            # jumping, strength, heading
    "MF": {"Creative midfielder": ("Kevin De Bruyne", 2017),
           "Deep playmaker": ("Toni Kroos", 2017),
           "Holding midfielder": ("Sergio Busquets", 2017),
           "Ball-winning midfielder": ("N'Golo Kanté", 2017),
           "Box-to-box midfielder": ("Leon Goretzka", 2017),
           "Wide midfielder": ("Juan Cuadrado", 2017)},
    "FW": {"Creative forward": ("Lionel Messi", 2017),
           "Penalty-box striker": ("Robert Lewandowski", 2017),
           "Wide forward": ("Mohamed Salah", 2017),
           "Pace-and-power striker": ("Jamie Vardy", 2017)},
}
ROLE_COLUMNS = ["dest_role_fte", "dest_role_mv_rank"]
FEATURE_COLUMNS = ["role"] + ROLE_COLUMNS
AUDIT_COLUMNS = ["role_ea_update", "dest_role_last_game", "dest_role_mv_last_date"]


# ---------------------------------------------------------------- population and EA link

def regular_seasons(games: pd.DataFrame, apps: pd.DataFrame, seasons) -> pd.DataFrame:
    """(player_id, season, minutes): league minutes per player and season, regulars only."""
    g = games.loc[(games.competition_type == "domestic_league") & games.season.isin(list(seasons)), ["game_id", "season"]]
    a = apps[["game_id", "player_id", "minutes_played"]].merge(g, on="game_id")
    m = a.groupby(["player_id", "season"]).minutes_played.sum().rename("minutes").reset_index()
    return m[m.minutes >= REGULAR_MINUTES]


def extend_link(ea: pd.DataFrame, tm_players: pd.DataFrame, player_ids, base_link: pd.DataFrame) -> pd.DataFrame:
    """The M2.8 link plus pass 1 (date of birth + name, D26) for players it doesn't cover, e.g.
    regulars of destination squads outside the big 5. EA ids already linked aren't reused."""
    todo = set(player_ids) - set(base_link.player_id)
    tm = tm_players[tm_players.player_id.isin(todo)][["player_id", "name", "dob"]].dropna(subset=["dob"])
    eap = (ea.sort_values("fifa_version").groupby("ea_player_id")
             .agg(long_name=("long_name", "last"), short_name=("short_name", "last"), dob=("dob", "first"))
             .reset_index())
    c = tm.merge(eap, on="dob")
    c["score"] = [_name_score(a, l, s) for a, l, s in zip(c.name, c.long_name, c.short_name)]
    extra = _best_unique(c[c.score >= PASS1_MIN], used_ea=set(base_link.ea_player_id)).assign(method="dob_name_squads")
    link = pd.concat([base_link[["player_id", "ea_player_id", "score", "method"]], extra], ignore_index=True)
    assert not link.player_id.duplicated().any() and not link.ea_player_id.duplicated().any()
    return link


def ea_season_rows(ea: pd.DataFrame) -> pd.DataFrame:
    """One row per EA player and season S (edition launched in September S): attributes standardised
    within the edition, EA position, broad position and the update date."""
    e = ea.copy()
    for c in OUTFIELD:
        g = e.groupby("fifa_version")[c]
        e[c] = (e[c] - g.transform("mean")) / g.transform("std")
    e["season"] = (e.fifa_version + 1999).astype(int)          # FIFA 18 -> 2017/18
    e["ea_position"] = e.player_positions.str.split(",").str[0].str.strip()
    e["broad_position"] = e.ea_position.map(BROAD)
    return e[["ea_player_id", "season", "update_as_of", "ea_position", "broad_position"] + OUTFIELD]


# ---------------------------------------------------------------- clustering

class PositionRoles:
    """Profile-shape k-means for one broad position, fitted on training rows."""

    def __init__(self, k: int, seed: int = SEED):
        self.k, self.seed = k, seed

    def _shape(self, rows: pd.DataFrame) -> np.ndarray:
        X = ((rows[OUTFIELD] - self.mu) / self.sd).fillna(0).to_numpy()
        X = X - X.mean(axis=1, keepdims=True)                   # remove each player's own level
        return X / self.scale

    def fit(self, rows: pd.DataFrame) -> "PositionRoles":
        self.mu, self.sd = rows[OUTFIELD].mean(), rows[OUTFIELD].std()
        X = ((rows[OUTFIELD] - self.mu) / self.sd).fillna(0).to_numpy()
        X = X - X.mean(axis=1, keepdims=True)
        self.scale = X.std(axis=0, keepdims=True)
        self.km = KMeans(n_clusters=self.k, n_init=20, random_state=self.seed).fit(X / self.scale)
        return self

    def predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = self._shape(rows)
        lab = self.km.predict(X)
        return lab, np.linalg.norm(X - self.km.cluster_centers_[lab], axis=1)


def k_selection(rows: pd.DataFrame, ks=range(2, 7), n_boot: int = 20, seed: int = SEED) -> pd.DataFrame:
    """Per position and k: bootstrap stability (ARI between the full fit and refits on resamples)."""
    out = []
    for pos in ROLE_K:
        r = rows[rows.broad_position == pos]
        for k in ks:
            base = PositionRoles(k, seed).fit(r)
            lab, _ = base.predict(r)
            rng = np.random.default_rng(seed)
            scores = [adjusted_rand_score(lab, PositionRoles(k, seed + b + 1).fit(r.iloc[rng.integers(0, len(r), len(r))]).predict(r)[0])
                      for b in range(n_boot)]
            out.append({"position": pos, "k": k, "stability_ari": np.mean(scores), "stability_sd": np.std(scores),
                        "smallest_cluster": np.bincount(lab).min(), "chosen": ROLE_K[pos] == k})
    return pd.DataFrame(out)


def fit_roles(rows: pd.DataFrame, seasons_train=TRAIN_SEASONS) -> dict[str, PositionRoles]:
    train = rows[rows.season.isin(list(seasons_train))]
    return {pos: PositionRoles(k).fit(train[train.broad_position == pos]) for pos, k in ROLE_K.items()}


def assign_roles(rows: pd.DataFrame, models: dict[str, PositionRoles], names: dict[str, dict[int, str]]) -> pd.DataFrame:
    """Role and distance to the role centre for every row; goalkeepers get the single GK role."""
    out = rows[["player_id", "season", "ea_player_id", "update_as_of", "ea_position", "broad_position"]].copy()
    out["role"], out["role_cluster"], out["distance"] = None, -1, np.nan
    out.loc[out.broad_position == "GK", "role"] = "Goalkeeper"
    for pos, m in models.items():
        sel = rows.broad_position == pos
        lab, dist = m.predict(rows[sel])
        out.loc[sel, "role_cluster"], out.loc[sel, "distance"] = lab, dist
        out.loc[sel, "role"] = [names[pos][int(j)] for j in lab]
    return out


def names_from_anchors(roles: pd.DataFrame, player_names: pd.Series) -> dict[str, dict[int, str]]:
    """{position: {cluster: role name}} from ROLE_ANCHORS; fails loudly if two anchors share a cluster."""
    names = {}
    for pos, anchors in ROLE_ANCHORS.items():
        m = {}
        for role, (name, season) in anchors.items():
            pid = player_names[player_names == name].index
            row = roles[roles.player_id.isin(pid) & (roles.season == season) & (roles.broad_position == pos)]
            assert len(row) == 1, f"anchor {name} {season} not found once as {pos}"
            j = int(row.role_cluster.iat[0])
            assert j not in m, f"anchors {m[j]} and {role} fall in the same {pos} cluster"
            m[j] = role
        assert len(m) == ROLE_K[pos], f"{pos}: {len(m)} anchors for {ROLE_K[pos]} clusters"
        names[pos] = m
    return names


def role_profiles(rows: pd.DataFrame, models: dict[str, PositionRoles], names: dict[str, dict[int, str]]) -> pd.DataFrame:
    """Mean profile-shape value of each attribute per role (positive = a relative strength)."""
    out = []
    for pos, m in models.items():
        cent = pd.DataFrame(m.km.cluster_centers_, columns=[c.split("_", 1)[1] for c in OUTFIELD])
        cent.insert(0, "role", [names[pos][j] for j in range(m.k)])
        cent.insert(0, "position", pos)
        out.append(cent)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- role-level competition features

def role_squad_features(t: pd.DataFrame, games: pd.DataFrame, apps: pd.DataFrame, roles: pd.DataFrame,
                        vals: pd.DataFrame) -> pd.DataFrame:
    """Per transfer: his role in season S, the destination's full-time players in that role
    (``dest_role_fte``) and his value rank among the destination's regulars in that role
    (``dest_role_mv_rank``, ties count half; NaN if nobody there plays his role). ``t`` needs KEY,
    ``feature_season`` and ``log_mv``."""
    t = t.reset_index(drop=True)
    r = roles[["player_id", "season", "role", "update_as_of"]]
    me = t[["player_id", "feature_season"]].merge(r.rename(columns={"season": "feature_season"}),
                                                  on=["player_id", "feature_season"], how="left")
    t = t.assign(role=me.role.values, role_ea_update=me.update_as_of.values)

    g = games.loc[games.competition_type == "domestic_league", ["game_id", "season", "date", "home_club_id", "away_club_id"]]
    cg = pd.concat([g[["game_id", "season", "date", "home_club_id"]].rename(columns={"home_club_id": "club_id"}),
                    g[["game_id", "season", "date", "away_club_id"]].rename(columns={"away_club_id": "club_id"})])
    tg = t[["to_club_id", "feature_season", "transfer_date"]].reset_index().merge(
        cg, left_on=["to_club_id", "feature_season"], right_on=["club_id", "season"])
    tg = tg[tg.date < tg.transfer_date]
    n_games = tg.groupby("index").game_id.nunique().reindex(t.index)
    last_game = tg.groupby("index").date.max().reindex(t.index)

    a = apps.loc[apps.minutes_played > 0, ["game_id", "player_id", "player_club_id", "minutes_played"]]
    ta = tg[["index", "game_id", "to_club_id", "feature_season"]].merge(
        a, left_on=["game_id", "to_club_id"], right_on=["game_id", "player_club_id"])
    ta = ta[ta.player_id.values != t.player_id.values[ta["index"].values]]
    squad = ta.groupby(["index", "player_id", "feature_season"]).minutes_played.sum().rename("minutes").reset_index()
    squad = squad.merge(r[["player_id", "season", "role"]].rename(columns={"season": "feature_season"}),
                        on=["player_id", "feature_season"], how="left")
    squad["same_role"] = squad.role.values == t.role.values[squad["index"].values]

    role_min = squad[squad.same_role].groupby("index").minutes.sum().reindex(t.index).fillna(0)
    fte = (role_min / (90 * n_games)).where((n_games > 0) & t.role.notna())

    reg = squad[(squad.minutes >= REGULAR_MINUTES) & squad.same_role].reset_index(drop=True)
    mv = latest_value(reg.player_id, t.transfer_date.values[reg["index"].values], vals)
    reg = pd.concat([reg, mv], axis=1)
    reg["his_mv"] = t.log_mv.values[reg["index"].values]
    reg = reg[reg.log_mv.notna()]
    below = (reg.log_mv < reg.his_mv) + 0.5 * (reg.log_mv == reg.his_mv)
    rank = below.groupby(reg["index"]).mean().reindex(t.index).where(t.log_mv.notna() & t.role.notna())

    out = t[KEY + ["role", "role_ea_update"]].copy()
    out["dest_role_fte"] = fte.values
    out["dest_role_mv_rank"] = rank.values
    out["dest_role_last_game"] = last_game.values
    out["dest_role_mv_last_date"] = reg.groupby("index").mv_date.max().reindex(t.index).values
    return out
