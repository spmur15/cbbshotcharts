"""
Build player_games_{gender}_{season}.parquet: one row per D-I player per game.

Run after build_data.py, because it reads data/games_{gender}_{season}.parquet.

Usage:
  python scripts/build_player_games.py --seasons 2027 --genders mbb
  python scripts/build_player_games.py --seasons 2027 --refresh      # re-download sources

Sources
  NCAA play-by-play   points by type, free throw trips, fouls drawn
  ESPN box scores     who played, minutes, starters, and a check on the totals

Definitions
  putback       unassisted made 2 within PUTBACK_SECONDS of the shooter's own offensive rebound
  self-created  any other unassisted made field goal
  and-1         free throw trip after a made basket; adds no true shooting attempt
  points        official box score points; the pts_ columns add up to pbp_points
  TSA           FGA + shooting-foul trips (not and-1s) + bonus trips
  TS%           ts_points / (2 * TSA); ts_points leaves out technical and flagrant free throws
"""

import argparse
import difflib
import re
import unicodedata

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

import build_data
from build_data import OUT, fetch, play_name

build_data.SOURCES["box"] = "{b}/espn_{e}_college_basketball_player_boxscores/player_box_{y}.parquet"

PUTBACK_SECONDS = 3
AND_ONE_SECONDS = 5   # the free throw is sometimes logged a few seconds after the basket
FOUL_SECONDS = 2      # allowed gap between a foul and its free throws

PBP_COLS = ["contest_id", "espn_game_id", "game_date", "period", "clock", "event_team",
            "event_team_espn_team_id", "home", "away", "event_description", "player_1_id",
            "player_1", "player_1_clean_name", "event_result", "shot_value", "is_field_goal", "is_free_throw",
            "is_assisted", "is_offensive_rebound", "ft_number", "ft_attempts", "ft_trip_id",
            "ft_trip_kind", "game_play_number"]
STATS = ["points", "fga", "fta", "tpm"]


# ---------------------------------------------------------------- loading
def load_pbp(path):
    n = pd.read_parquet(path, columns=PBP_COLS).reset_index(drop=True)
    n["contest_id"] = n["contest_id"].astype(str)
    mmss = n["clock"].str.split(":", expand=True).astype(float)
    n["sec"] = mmss[0] * 60 + mmss[1]
    for c in ("is_field_goal", "is_free_throw", "is_assisted", "is_offensive_rebound"):
        n[c] = n[c].fillna(False).astype(bool)
    n["made"] = n["event_result"].eq("made")
    n["desc"] = n["event_description"].fillna("")
    n["team_id"] = pd.to_numeric(n["event_team_espn_team_id"], errors="coerce").astype("Int64")
    n["espn_game_id"] = pd.to_numeric(n["espn_game_id"], errors="coerce").astype("Int64")
    n["row"] = n.index
    return fill_player_ids(n)


def fill_player_ids(n):
    """Some players have only a raw name (ROBBIE.AVILA) and no NCAA id in some or all games.
    Use the id that name has elsewhere for the same team, else the name written in the play
    description ("raw:TCU:Robbie Avila"), which also separates teammates like a III and a IV."""
    raw = n["player_1"].where(~n["player_1"].fillna("TEAM").str.upper().isin(["TEAM", ""]))
    miss = n["player_1_id"].isna() & raw.notna()
    known = n[n["player_1_id"].notna()].groupby(["event_team", "player_1"])["player_1_id"].agg(["first", "nunique"])
    known = known.loc[known["nunique"] == 1, "first"].to_dict()
    written = play_name(n.loc[miss, "desc"]).fillna(raw[miss].str.replace(".", " ", regex=False).str.title())
    n["player_1_id"] = n["player_1_id"].astype(object)
    n["player_1_clean_name"] = n["player_1_clean_name"].astype(object)
    n.loc[miss, "player_1_id"] = [known.get((t, r), f"raw:{t}:{w}")
                                  for t, r, w in zip(n.loc[miss, "event_team"], raw[miss], written)]
    n.loc[miss, "player_1_clean_name"] = written
    # the team id is also blank on some of these rows
    ids = n.dropna(subset=["team_id"]).drop_duplicates("event_team").set_index("event_team")["team_id"]
    n["team_id"] = n["team_id"].fillna(n["event_team"].map(ids))
    return n


def load_box(path):
    b = pd.read_parquet(path)
    b = b.rename(columns={
        "game_id": "espn_game_id", "athlete_id": "espn_player_id", "athlete_display_name": "player",
        "athlete_position_abbreviation": "position", "field_goals_attempted": "fga",
        "free_throws_attempted": "fta", "three_point_field_goals_made": "tpm"})
    for c in STATS + ["minutes"]:
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b["date"] = pd.to_datetime(b["game_date"]).dt.normalize()
    keep = ["espn_game_id", "date", "team_id", "espn_player_id", "player", "position", "starter", "minutes"]
    b = b[(b["minutes"].fillna(0) > 0) | (b["points"].fillna(0) > 0)].dropna(subset=["espn_player_id"])
    b = b[keep + STATS].drop_duplicates(["espn_game_id", "team_id", "espn_player_id"])
    return b.astype({"espn_game_id": "Int64", "team_id": "Int64", "espn_player_id": "Int64"})


def fill_game_ids(n, b):
    """Find the ESPN game id for NCAA games missing one, using the date and both teams."""
    miss = n[n["espn_game_id"].isna() & n["team_id"].notna()]
    if miss.empty:
        return n
    g = miss.groupby("contest_id").agg(date=("game_date", "first"),
                                       teams=("team_id", lambda s: frozenset(s.astype(int))))
    g["date"] = pd.to_datetime(g["date"])
    e = b.groupby("espn_game_id").agg(date=("date", "first"),
                                      teams=("team_id", lambda s: frozenset(s.astype(int))))
    lookup = {(r.date, r.teams): i for i, r in e.iterrows()}
    found = {c: lookup.get((r.date, r.teams)) for c, r in g.iterrows()}
    n["espn_game_id"] = n["espn_game_id"].fillna(
        n["contest_id"].map(pd.Series(found, dtype="Int64"))).astype("Int64")
    print(f"  ESPN ids missing for {len(g)} games, recovered {sum(v is not None for v in found.values())}")
    return n


# ---------------------------------------------------------------- free throw trips
def foul_kind(text):
    t = text.lower()
    if "flagrant" in t:
        return "flagrant"
    if "technical" in t:
        return "technical"
    return "shooting" if "shooting" in t else "bonus"


def build_trips(n):
    """One row per free throw trip, labelled shooting / and_one / bonus / technical / flagrant.
    Returns (trips, trip number for each free throw row)."""
    f = n[n["is_free_throw"] & n["player_1_id"].notna()].copy()
    t = (f.groupby(["contest_id", "ft_trip_id"])
         .agg(period=("period", "first"), sec=("sec", "max"), end=("sec", "min"),
              team=("event_team", "first"), pid=("player_1_id", "first"),
              att=("ft_attempts", "max"), nums=("ft_number", lambda s: frozenset(s.dropna())),
              source_kind=("ft_trip_kind", "first"))
         .reset_index().sort_values(["contest_id", "ft_trip_id"]).reset_index(drop=True))

    # Join trips the source split in two (for example 1of2 and 2of2 logged seconds apart)
    parent, open_trip = {}, {}
    for r in t.itertuples():
        key = (r.contest_id, r.period, r.team, r.pid, r.att)
        p = open_trip.get(key)
        whole = len(r.nums) >= (r.att or 1)
        if p and not whole and not (p[1] & r.nums) and abs(p[2] - r.sec) <= 60:
            parent[r.Index] = p[0]
            p[1] |= set(r.nums)
        elif not whole:
            open_trip[key] = [r.Index, set(r.nums), r.sec]
    t["trip"] = [parent.get(i, i) for i in t.index]
    f = f.merge(t[["contest_id", "ft_trip_id", "trip"]], on=["contest_id", "ft_trip_id"], how="left")
    row_trip = f.set_index("row")["trip"]
    t = t[t["trip"] == t.index].copy()

    # Fouls that awarded free throws, with the player who was fouled
    is_foul = n["desc"].str.contains(r"foul (?:personal|offensive|\w*technical)", case=False)
    fl = n[is_foul & n["desc"].str.contains("freethrow|oneandone")].copy()
    fl["opp"] = np.where(fl["event_team"] == fl["home"], fl["away"], fl["home"])
    fl["kind"] = fl["desc"].map(foul_kind)
    fl["award"] = pd.to_numeric(fl["desc"].str.extract(r"(\d)freethrow")[0])
    fl["foul"] = fl.index
    drawn = (n[n["desc"].str.contains("foulon")]
             .groupby(["contest_id", "period", "sec", "event_team"])["player_1_id"].agg(frozenset)
             .rename("drawn").reset_index().rename(columns={"event_team": "opp"}))
    fl = fl.merge(drawn, on=["contest_id", "period", "sec", "opp"], how="left")

    # Pair each trip with one foul, best fit first
    c = t.merge(fl[["contest_id", "period", "opp", "sec", "kind", "award", "foul", "drawn"]],
                left_on=["contest_id", "period", "team"], right_on=["contest_id", "period", "opp"],
                suffixes=("", "_foul"))
    gap = (c["sec_foul"] - c["sec"]).abs()
    c = c[gap <= FOUL_SECONDS].copy()
    c["gap"] = gap
    count_ok = np.where(c["award"].isna(), c["att"] <= 2, c["award"] == c["att"])
    is_drawn = np.array([isinstance(d, frozenset) and p in d for d, p in zip(c["drawn"], c["pid"])])
    personal = c["kind"].isin(["shooting", "bonus"]).to_numpy()
    c["cost"] = c["gap"] + 4 * ~count_ok + np.where(personal, 2 * ~is_drawn, 1)
    kind, used = {}, set()
    for r in c.sort_values(["cost", "trip"]).itertuples():
        if r.trip not in kind and r.foul not in used:
            kind[r.trip] = r.kind
            used.add(r.foul)
    t["kind"] = t["trip"].map(kind)
    t["foul_matched"] = t["kind"].notna()
    t["kind"] = t["kind"].fillna(t["source_kind"].replace("and_one", "shooting")).astype(object)

    # And-1 = one shooting-foul free throw after the same player's made basket
    fg = n[n["is_field_goal"] & n["made"]][["contest_id", "period", "player_1_id", "sec"]]
    m = t[t["att"] == 1].merge(fg, left_on=["contest_id", "period", "pid"],
                               right_on=["contest_id", "period", "player_1_id"], suffixes=("", "_fg"))
    lag = m["sec_fg"] - m["sec"]
    after_make = t["trip"].isin(m.loc[lag.between(-1, AND_ONE_SECONDS), "trip"])
    single = t["att"] == 1
    t["after_make"] = after_make
    t.loc[single & t["kind"].eq("shooting"), "kind"] = "and_one"
    t.loc[single & t["kind"].isna(), "kind"] = np.where(
        after_make[single & t["kind"].isna()], "and_one", "bonus")
    t.loc[t["kind"].isna(), "kind"] = np.where(t.loc[t["kind"].isna(), "att"] == 3, "shooting", "bonus")
    return t, row_trip


# ---------------------------------------------------------------- putbacks
def find_putbacks(n):
    """Row numbers of unassisted made 2s right after the shooter's own offensive rebound."""
    fg = n[n["is_field_goal"] & n["made"] & ~n["is_assisted"] & n["shot_value"].eq(2)]
    reb = n[n["is_offensive_rebound"] & n["player_1_id"].notna()]
    key = ["contest_id", "period", "player_1_id"]
    j = fg[key + ["sec", "row"]].merge(reb[key + ["sec"]], on=key, suffixes=("", "_reb"))
    return set(j.loc[(j["sec_reb"] - j["sec"]).between(0, PUTBACK_SECONDS), "row"])


# ---------------------------------------------------------------- player stats from play-by-play
def pbp_player_games(n):
    trips, row_trip = build_trips(n)
    put = n["row"].isin(find_putbacks(n))
    fg, ft = n["is_field_goal"], n["is_free_throw"]
    val = n["shot_value"].fillna(0)
    pts = np.where(n["made"], np.where(ft, 1, np.where(fg, val, 0)), 0)
    dead = n["row"].map(row_trip).map(trips.set_index("trip")["kind"]).isin(["technical", "flagrant"])
    s = pd.DataFrame({
        "points": pts,
        "pts_assisted": pts * (fg & n["is_assisted"]),
        "pts_self_created": pts * (fg & ~n["is_assisted"] & ~put),
        "pts_putback": pts * (fg & put),
        "pts_ft": pts * ft,
        "fgm": fg & n["made"], "fga": fg,
        "tpm": fg & n["made"] & val.eq(3), "tpa": fg & val.eq(3),
        "ftm": ft & n["made"], "fta": ft,
        "tech_flagrant_ft_pts": pts * (ft & dead),
    }).astype(int)
    key = ["contest_id", "player_1_id"]
    has = n["player_1_id"].notna()
    out = pd.concat([n[key + ["team_id", "event_team"]], s], axis=1)[has]
    out = out.groupby(key + ["team_id", "event_team"], dropna=False).sum().reset_index()

    k = pd.crosstab([trips["contest_id"], trips["pid"]], trips["kind"]).reindex(
        columns=["shooting", "and_one", "bonus", "technical", "flagrant"], fill_value=0)
    three = trips[(trips["kind"] == "shooting") & (trips["att"] == 3)].groupby(["contest_id", "pid"]).size()
    k["three_shot_fouls_drawn"] = three
    k = k.fillna(0).astype(int).rename(columns={
        "shooting": "shooting_foul_trips", "and_one": "and_ones", "bonus": "bonus_trips",
        "technical": "technical_trips", "flagrant": "flagrant_trips"})
    out = out.merge(k, left_on=key, right_index=True, how="left")
    out[k.columns] = out[k.columns].fillna(0).astype(int)
    return out.rename(columns={"player_1_id": "ncaa_player_id"}), trips


# ---------------------------------------------------------------- NCAA id -> ESPN id
def clean(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z\s]", "", s.replace("-", " "))
    return " ".join(re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s).split())


def same_last(a, b):
    """True if one name's last word is in the other (covers two-surname names)."""
    a, b = a.split(), b.split()
    return bool(a and b) and (a[-1] in b[1:] or b[-1] in a[1:] or a[-1] == b[-1])


def build_crosswalk(p, names, b):
    """Match players within each team by name, then by game stats, then by close spelling."""
    a_all = p.groupby(["team_id", "ncaa_player_id"]).size().reset_index()[["team_id", "ncaa_player_id"]]
    a_all["k"] = a_all["ncaa_player_id"].map(names).map(clean)
    e_all = b.groupby(["team_id", "espn_player_id"])["player"].first().reset_index()
    e_all["k"] = e_all["player"].map(clean)
    m = p.merge(b, on=["espn_game_id", "team_id"], suffixes=("", "_box"))
    m = m[(m["fga"] + m["fta"]) > 0]
    m["ok"] = np.logical_and.reduce([m[c] == m[f"{c}_box"] for c in STATS])
    agree = m.groupby(["team_id", "ncaa_player_id", "espn_player_id"])["ok"].agg(["sum", "count"])
    agree = {k: (s, c) for k, s, c in zip(agree.index, agree["sum"], agree["count"])}
    espn = dict(tuple(e_all.groupby("team_id")))
    rows = []
    for team, a in a_all.groupby("team_id"):
        if team not in espn:
            continue
        A, E = list(zip(a["ncaa_player_id"], a["k"])), list(zip(espn[team]["espn_player_id"], espn[team]["k"]))
        for x in list(A):
            same = [y for y in E if y[1] == x[1]]
            if len(same) == 1 and sum(z[1] == x[1] for z in A) == 1:
                rows.append((team, x[0], same[0][0], "name"))
                A.remove(x), E.remove(same[0])
        if not A or not E:
            continue
        info, score = {}, np.zeros((len(A), len(E)))
        for i, x in enumerate(A):
            for j, y in enumerate(E):
                s, c = agree.get((team, x[0], y[0]), (0, 0))
                sim = difflib.SequenceMatcher(None, x[1], y[1]).ratio()
                last = same_last(x[1], y[1])
                share = s / c if c else 0
                info[i, j] = (c, share, sim, last)
                score[i, j] = share * min(c, 4) / 4 + sim + 0.3 * last
        for i, j in zip(*linear_sum_assignment(-score)):
            c, share, sim, last = info[i, j]
            if c >= 3 and share >= 0.8:
                rows.append((team, A[i][0], E[j][0], "stats"))
            elif (last or sim >= 0.75) and (c == 0 or share >= 0.5):
                rows.append((team, A[i][0], E[j][0], "close name"))
    x = pd.DataFrame(rows, columns=["team_id", "ncaa_player_id", "espn_player_id", "match_method"])
    return pd.concat([x, second_identities(x, a_all, e_all, p, agree)], ignore_index=True)


def second_identities(x, a_all, e_all, p, agree):
    """Some players appear under two NCAA identities (an id in some games, a raw name in others).
    Link the leftover one to the same ESPN player if the two never appear in the same game."""
    played = p.groupby(["team_id", "ncaa_player_id"])["contest_id"].agg(set).to_dict()
    linked = x.groupby(["team_id", "espn_player_id"])["ncaa_player_id"].agg(list).to_dict()
    used = set(x["ncaa_player_id"])
    espn = dict(tuple(e_all.groupby("team_id")))
    rows = []
    for team, pid, k in a_all[~a_all["ncaa_player_id"].isin(used)].itertuples(index=False):
        best = None
        for eid, ek in zip(*(espn[team][c] for c in ("espn_player_id", "k"))) if team in espn else ():
            if any(played[team, pid] & played[team, o] for o in linked.get((team, eid), [])):
                continue
            s, c = agree.get((team, pid, eid), (0, 0))
            last = same_last(k, ek)
            share = s / c if c else 0
            if (c >= 3 and share >= 0.8) or (c >= 1 and share >= 0.5 and last) or (
                    c == 0 and difflib.SequenceMatcher(None, k, ek).ratio() >= 0.8):
                best = max(best or (-1,), (share * min(c, 4) + last, eid))
        if best:
            rows.append((team, pid, best[1], "second identity"))
            linked.setdefault((team, best[1]), []).append(pid)
    return pd.DataFrame(rows, columns=x.columns)


# ---------------------------------------------------------------- main
def build(gender, season, refresh=False):
    print(f"player games {gender} {season}", flush=True)
    n = load_pbp(fetch("pbp", gender, season, refresh))
    b = load_box(fetch("box", gender, season, refresh))
    n = fill_game_ids(n, b)
    games = pd.read_parquet(OUT / f"games_{gender}_{season}.parquet")
    games["game_id"] = games["game_id"].astype(str)

    p, trips = pbp_player_games(n)
    ids = n.drop_duplicates("contest_id").set_index("contest_id")["espn_game_id"]
    p["espn_game_id"] = p["contest_id"].map(ids).astype("Int64")
    names = n.dropna(subset=["player_1_id"]).drop_duplicates("player_1_id").set_index("player_1_id")["player_1_clean_name"]
    x = build_crosswalk(p, names, b)
    p = p.merge(x, on=["team_id", "ncaa_player_id"], how="left")

    # Box score rows for games that have play-by-play; keep players who never show up in it
    b = b[b["espn_game_id"].isin(p["espn_game_id"].dropna())]
    box = b.rename(columns={c: f"box_{c}" for c in STATS}).drop(columns="date")
    j = p.merge(box, on=["espn_game_id", "team_id", "espn_player_id"], how="outer", indicator=True)
    contest = p.dropna(subset=["espn_game_id"]).drop_duplicates("espn_game_id").set_index("espn_game_id")["contest_id"]
    j["contest_id"] = j["contest_id"].fillna(j["espn_game_id"].map(contest))
    team = p.dropna(subset=["team_id"]).drop_duplicates("team_id").set_index("team_id")["event_team"]
    j["team"] = j["event_team"].fillna(j["team_id"].map(team))
    j["player"] = j["player"].fillna(j["ncaa_player_id"].map(names))
    real = x[~x["ncaa_player_id"].astype(str).str.startswith("raw:")]
    season_ids = real.drop_duplicates(["team_id", "espn_player_id"]).set_index(["team_id", "espn_player_id"])["ncaa_player_id"]
    look = pd.Series(list(zip(j["team_id"], j["espn_player_id"])), index=j.index).map(season_ids.to_dict())
    raw = j["ncaa_player_id"].astype(str).str.startswith("raw:")
    j["ncaa_player_id"] = j["ncaa_player_id"].where(~raw).fillna(look)
    num = [c for c in p.columns if c.startswith(("pts_", "tech_")) or c.endswith(("trips", "drawn"))
           or c in ("points", "fgm", "fga", "tpm", "tpa", "ftm", "fta", "and_ones")]
    j[num] = j[num].fillna(0).astype("int16")

    j["shooting_fouls_drawn"] = j["shooting_foul_trips"] + j["and_ones"]
    j["tsa"] = j["fga"] + j["shooting_foul_trips"] + j["bonus_trips"]
    j["ts_points"] = j["points"] - j["tech_flagrant_ft_pts"]
    j["stats_match_box"] = np.logical_and.reduce([j[c] == j[f"box_{c}"] for c in STATS])
    j = j.merge(games[["game_id", "team", "game_date", "opponent", "location", "quad", "team_d1", "opp_d1",
                       "team_score", "opp_score"]],
                left_on=["contest_id", "team"], right_on=["game_id", "team"], how="left")
    # Official points come from the box score; pbp_points is what the play-by-play adds up to
    team_pbp = j.groupby(["contest_id", "team"])["points"].transform("sum")
    j["pbp_points"] = j["points"]
    j["points"] = j["box_points"].fillna(j["pbp_points"]).astype("int16")
    team_points = j.groupby(["contest_id", "team"])["points"].transform("sum")
    j["pbp_complete"] = (team_pbp - np.maximum(j["team_score"], team_points)).abs() <= 3
    j["season"], j["gender"] = season, gender
    j["minutes"] = j["minutes"].astype("Int16")
    j["starter"] = j["starter"].astype("boolean")
    for c in ("team_score", "opp_score", "espn_player_id"):
        j[c] = j[c].astype("Int64")
    cols = ["season", "gender", "game_id", "espn_game_id", "game_date", "team", "opponent", "location", "quad",
            "team_d1", "opp_d1", "team_score", "opp_score", "espn_player_id", "ncaa_player_id", "player",
            "position", "starter", "minutes", "points", "pbp_points", "pts_assisted", "pts_self_created", "pts_putback",
            "pts_ft", "fgm", "fga", "tpm", "tpa", "ftm", "fta", "shooting_foul_trips", "and_ones",
            "bonus_trips", "technical_trips", "flagrant_trips", "shooting_fouls_drawn",
            "three_shot_fouls_drawn", "tsa", "ts_points", "stats_match_box", "pbp_complete"]
    for c in ("shooting_fouls_drawn", "tsa", "ts_points"):
        j[c] = j[c].astype("int16")
    # Someone in the play-by-play but not the box score, with no stats, did not really play
    ghost = (j["_merge"] == "left_only") & j["minutes"].isna() & (j["points"] + j["fga"] + j["fta"] == 0)
    # D-I teams only: many non-D-I opponents have no team or player ids
    full = j[~ghost & j["team_d1"].fillna(False).astype(bool)].copy()
    out = full[cols].sort_values(["team", "player", "game_date"]).reset_index(drop=True)

    check(out, trips)
    table = pa.Table.from_pandas(out, preserve_index=False)
    stamp = {b"built_at": pd.Timestamp.now(tz="UTC").isoformat().encode()}
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **stamp})
    path = OUT / f"player_games_{gender}_{season}.parquet"
    pq.write_table(table, path, row_group_size=20_000, compression="zstd")
    print(f"  wrote {path.name}: {len(out):,} rows, {path.stat().st_size / 1e6:.1f} MB", flush=True)
    return full, trips, x


def check(o, trips):
    """Stop the build if the output looks wrong, so bad data never replaces good data."""
    print(f"  {o['game_id'].nunique():,} games, {len(o):,} player-games, "
          f"{o['minutes'].notna().mean():.2%} of D-I rows with minutes, "
          f"{o['stats_match_box'].mean():.2%} match box score, "
          f"{trips['foul_matched'].mean():.1%} of free throw trips matched to a foul")
    split = o[["pts_assisted", "pts_self_created", "pts_putback", "pts_ft"]].sum(axis=1)
    assert (split == o["pbp_points"]).all(), "point types do not add up to points"
    assert not o[o["espn_player_id"].notna()].duplicated(["game_id", "team", "espn_player_id"]).any(), "duplicate players"
    assert o["game_date"].notna().mean() > 0.99, "rows missing game info"
    assert o["stats_match_box"].mean() > 0.97, "too many box score mismatches"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--genders", nargs="+", default=["mbb", "wbb"])
    ap.add_argument("--refresh", action="store_true", help="re-download source files")
    a = ap.parse_args()
    for season in a.seasons:
        for gender in a.genders:
            build(gender, season, a.refresh)
