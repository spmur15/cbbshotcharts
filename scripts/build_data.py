"""
Build cbbshotcharts data files from the SportsDataverse NCAA archive.

For each season and gender this writes two files to data/:
  shots_{gender}_{season}.parquet  one row per field goal attempt (both teams)
  games_{gender}_{season}.parquet  one row per team per game, with location and quad

Usage:
  python scripts/build_data.py --seasons 2022 2023 2024 2025 2026   # past seasons
  python scripts/build_data.py --seasons 2027                       # current season

Season = the year the season ends (2027 = 2026-27). Gender = mbb or wbb.
Inputs that you maintain live in raw/:
  raw/net/NET_mensWomensSelectionSunday_22-26.csv   final NET for past seasons
  raw/net/Mens_NET27.xlsx, raw/net/Womens_NET27.xlsx  latest NET for the current season
  raw/location_overrides.csv                         fixes for home/away/neutral
  raw/player_aliases.csv                             one name for players listed under two
"""

import argparse
import glob
import os
import re
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
CACHE = ROOT / ".cache"
OUT = ROOT / "data"

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SOURCES = {
    "shots": "{b}/ncaa_{g}_shots/ncaa_{g}_shots_{y}.parquet",
    "pbp": "{b}/ncaa_{g}_pbp/ncaa_{g}_pbp_{y}.parquet",
    "schedule": "{b}/ncaa_{g}_schedule/ncaa_{g}_schedule_{y}.parquet",
    "espn_schedule": "{b}/espn_{e}_college_basketball_schedules/{g}_schedule_{y}.parquet",
}
ESPN_NAME = {"mbb": "mens", "wbb": "womens"}
NET_NAME = {"mbb": "Mens", "wbb": "Womens"}

# Shot tags that appear in the NCAA play description
TAGS = {
    "fastbreak": "fastbreak",
    "second_chance": "2ndchance",
    "from_turnover": "fromturnover",
    "in_paint": "pointsinthepaint",
    "blocked": "blocked",
}

# Upper NET cutoffs for (Q1A, Q1, Q2, Q3) by game location; anything above Q3 is Q4.
# Men's and women's use different ranges. Women's has no official Q1A/Q1B split,
# so women's Q1 games are labelled "Q1".
QUAD_CUTOFFS = {
    "mbb": {"Home": (15, 30, 75, 160), "Neutral": (25, 50, 100, 200), "Away": (40, 75, 135, 240)},
    "wbb": {"Home": (None, 25, 55, 90), "Neutral": (None, 35, 65, 105), "Away": (None, 45, 80, 130)},
}

LINEUP_COLS = {side: [f"{side}_{i}_clean_name" for i in range(1, 6)] for side in ("home", "away")}
LINEUP_RAW = {side: [f"{side}_{i}" for i in range(1, 6)] for side in ("home", "away")}


# ---------------------------------------------------------------- downloads
def fetch(kind, gender, season, refresh=False, tries=4):
    """Download one source file into .cache/ and return its path.
    Gives up on a stalled connection after 2 minutes and retries a few times."""
    url = SOURCES[kind].format(b=BASE, g=gender, e=ESPN_NAME[gender], y=season)
    path = CACHE / f"{kind}_{gender}_{season}.parquet"
    if path.exists() and not refresh:
        return path
    CACHE.mkdir(exist_ok=True)
    tmp = path.with_suffix(".part")
    for attempt in range(1, tries + 1):
        try:
            start = time.time()
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            tmp.replace(path)
            print(f"  downloaded {path.name} ({path.stat().st_size / 1e6:.0f} MB, "
                  f"{time.time() - start:.0f}s)", flush=True)
            return path
        except Exception as e:
            print(f"  download failed ({e}), attempt {attempt} of {tries}", flush=True)
            if attempt == tries:
                raise
            time.sleep(15 * attempt)


# ---------------------------------------------------------------- NET
def load_net(gender, season):
    """Return {team: NET rank} for one season."""
    past = RAW / "net" / "NET_mensWomensSelectionSunday_22-26.csv"
    df = pd.read_csv(past)
    df = df[(df["year"] == season) & (df["type"] == NET_NAME[gender])]
    if df.empty:
        # Current season: newest file named like Mens_NET27.xlsx
        files = sorted(glob.glob(str(RAW / "net" / f"{NET_NAME[gender]}_NET{season % 100:02d}*.xlsx")))
        if not files:
            raise FileNotFoundError(f"No NET rankings for {gender} {season}")
        df = pd.read_excel(files[-1], engine="calamine")
    team = df["Team"].str.replace(r"\(AQ\)$", "", regex=True).str.strip()
    return dict(zip(team, df["NET Rank"].astype(int)))


def quad(rank, location, gender="mbb"):
    if pd.isna(rank):
        return "Non-D1"
    q1a, q1, q2, q3 = QUAD_CUTOFFS[gender][location]
    if q1a is None and rank <= q1:
        return "Q1"
    if q1a is not None and rank <= q1a:
        return "Q1A"
    if rank <= q1:
        return "Q1B"
    if rank <= q2:
        return "Q2"
    if rank <= q3:
        return "Q3"
    return "Q4"


# ---------------------------------------------------------------- games
def build_games(gender, season, shots_raw, pbp_ids):
    sched = pd.read_parquet(fetch("schedule", gender, season)).drop_duplicates("contest_id")
    sched = sched[sched["home_score"].notna()].copy()
    sched["contest_id"] = sched["contest_id"].astype(str)
    sched["game_date"] = pd.to_datetime(sched["game_date"], format="%m/%d/%Y")

    # ESPN game id comes from the shot / play-by-play files
    ids = pd.concat([
        shots_raw[["contest_id", "espn_game_id"]],
        pbp_ids[["contest_id", "espn_game_id"]],
    ]).dropna().drop_duplicates("contest_id")
    sched = sched.merge(ids, on="contest_id", how="left")

    # Neutral-site flag from ESPN's schedule
    espn = pd.read_parquet(fetch("espn_schedule", gender, season), columns=["game_id", "neutral_site"])
    espn = espn.drop_duplicates("game_id")
    espn["espn_game_id"] = espn["game_id"].astype("Int64").astype(str)
    sched["espn_game_id"] = pd.to_numeric(sched["espn_game_id"], errors="coerce").astype("Int64").astype(str)
    sched = sched.merge(espn[["espn_game_id", "neutral_site"]], on="espn_game_id", how="left")
    sched["neutral"] = sched["neutral_site"].astype("boolean").fillna(False).astype(bool)

    # Your corrections win over everything else
    ov = pd.read_csv(RAW / "location_overrides.csv", dtype=str)
    ov = ov[(ov["season"] == str(season)) & (ov["gender"] == gender)]
    for _, r in ov.iterrows():
        hit = (sched["game_date"] == pd.Timestamp(r["date"])) & (
            ((sched["home"] == r["home"]) & (sched["away"] == r["away"]))
            | ((sched["home"] == r["away"]) & (sched["away"] == r["home"]))
        )
        if hit.sum() != 1:
            print(f"  ! override matched {hit.sum()} games: {r.to_dict()}")
            continue
        loc = r["location"].strip().lower()
        if loc == "neutral":
            sched.loc[hit, "neutral"] = True
        else:  # 'home' means the override's home team really was at home
            sched.loc[hit, "neutral"] = False
            if sched.loc[hit, "home"].iloc[0] != r["home"]:
                sched.loc[hit, ["home", "away", "home_score", "away_score"]] = (
                    sched.loc[hit, ["away", "home", "away_score", "home_score"]].values
                )

    net = load_net(gender, season)
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        t = pd.DataFrame({
            "season": season,
            "gender": gender,
            "game_id": sched["contest_id"],
            "espn_game_id": sched["espn_game_id"].replace("<NA>", None),
            "game_date": sched["game_date"],
            "team": sched[side],
            "opponent": sched[other],
            "location": np.where(sched["neutral"], "Neutral", side.capitalize()),
            "team_score": sched[f"{side}_score"].astype(int),
            "opp_score": sched[f"{other}_score"].astype(int),
        })
        rows.append(t)
    games = pd.concat(rows, ignore_index=True)
    games["team_net"] = games["team"].map(net).astype("Int16")
    games["opp_net"] = games["opponent"].map(net).astype("Int16")
    games["quad"] = [quad(r, l, gender) for r, l in zip(games["opp_net"], games["location"])]
    games["team_d1"] = games["team"].isin(net)
    games["opp_d1"] = games["opponent"].isin(net)
    return games.sort_values(["team", "game_date"]).reset_index(drop=True)


# ---------------------------------------------------------------- player names
# Every play starts with the player's name: "TJ Cope, 2pt layup ...", "Sam Simmons Jr., foulon"
PLAY_NAME = r"^(.*?),?\s+(?:\S*pt |foul|rebound|substitution|turnover|assist|steal|block|freethrow|jumpball)"


def play_name(desc):
    """The player's name as written at the start of a play description."""
    name = desc.str.extract(PLAY_NAME)[0].str.replace(r"\s+", " ", regex=True).str.strip(" ,")
    return name.where(name.ne("") & ~name.str.upper().isin(["TEAM"]))


def name_lookup(pbp_path):
    """{(team, RAW.NAME): display name}. The source leaves the clean name blank for players
    it has no NCAA id for, so those come from the play descriptions."""
    p = pd.read_parquet(pbp_path, columns=["event_team", "player_1", "player_1_clean_name", "event_description"])
    p = p[p["player_1"].notna() & p["player_1"].str.upper().ne("TEAM")]
    key = ["event_team", "player_1"]
    clean = p.dropna(subset=["player_1_clean_name"]).groupby(key)["player_1_clean_name"].first()
    rest = p[p["player_1_clean_name"].isna()]
    rest = rest.assign(name=play_name(rest["event_description"].fillna(""))).dropna(subset=["name"])

    def usual(v):   # None if two teammates share the raw name (Marvin McGhee III and IV)
        share = v.value_counts(normalize=True)
        return share.index[0] if share.iloc[0] >= 0.8 else None

    written = rest.groupby(key)["name"].agg(usual).dropna()
    return {**written.to_dict(), **clean.to_dict()}


def load_aliases(gender, season):
    """{(team, name): name to use} for players the source lists under two names."""
    a = pd.read_csv(RAW / "player_aliases.csv", dtype=str)
    a = a[(a["season"] == str(season)) & (a["gender"] == gender)]
    return dict(zip(zip(a["team"], a["name"]), a["use_name"]))


def use_aliases(team, name, aliases):
    """Swap in the preferred name wherever a (team, name) pair has one."""
    teams = {t for t, _ in aliases}
    name = name.astype(object)
    rows = team.isin(teams) & name.notna()
    name[rows] = [aliases.get(k, k[1]) for k in zip(team[rows], name[rows])]
    return name


def shooter_codes(raw):
    """The ways the shot file can abbreviate a name: GAVIN.PLACIDE -> gaplacide, gavinplacide."""
    parts = [w for w in re.split(r"[.\s]+", raw.lower()) if w]
    if len(parts) < 2:
        return {"".join(parts)}
    return {parts[0][:2] + "".join(parts[1:]), "".join(parts),
            "".join(w[:2] for w in parts[:-1]) + parts[-1]}


def fill_shooters(j, names):
    """Name the shooters the source left blank, from the matched play or the shooter code."""
    blank = j["shooter_clean_name"].isna()
    if not blank.any():
        return j
    teams = {}
    for (team, raw), name in names.items():
        for code in shooter_codes(raw):
            teams.setdefault((team, code), set()).add((raw, name))
    b = j[blank]
    written = play_name(b["event_description"].fillna(""))
    found, ids = [], []
    for team, code, raw, clean, wrote, pid in zip(b["team_id"], b["shooter_id"].fillna("").str.lower(), b["player_1"],
                                                  b["player_1_clean_name"], written, b["player_1_id"]):
        options = teams.get((team, code), set())
        if isinstance(raw, str) and code in shooter_codes(raw):       # the play confirms the code
            found.append(clean if isinstance(clean, str) else wrote if isinstance(wrote, str) else names.get((team, raw)))
            ids.append(pid)
        else:                                                         # no play: only if one player fits
            found.append(next(iter(options))[1] if len(options) == 1 else None)
            ids.append(None)
    j["shooter_clean_name"] = j["shooter_clean_name"].astype(object)
    j["shooter_player_id"] = j["shooter_player_id"].astype(object)
    j.loc[blank, "shooter_clean_name"] = found
    j.loc[blank, "shooter_player_id"] = ids
    return j


# ---------------------------------------------------------------- shots
def build_shots(gender, season, shots_raw, pbp_path):
    s = shots_raw[shots_raw["point_value"].isin([2, 3])].copy()

    cols = (["contest_id", "period", "clock", "event_description", "event_result",
             "shot_value", "event_team", "player_1", "player_1_id", "player_1_clean_name"]
            + LINEUP_COLS["home"] + LINEUP_COLS["away"] + LINEUP_RAW["home"] + LINEUP_RAW["away"]
            + ["home", "away"])
    p = pd.read_parquet(pbp_path, columns=cols, filters=[("shot_value", "in", [2, 3])])
    desc = p["event_description"].fillna("")
    p = p[p["event_result"].isin(["made", "missed"]) & ~desc.str.contains("freethrow", case=False)].copy()

    mmss = p["clock"].str.split(":", expand=True).astype(float)
    p["sec_left"] = (mmss[0] * 60 + mmss[1]).round()
    p["made"] = p["event_result"] == "made"
    p["team_id"] = p["event_team"]
    p["point_value"] = p["shot_value"].astype(int)
    s["sec_left"] = s["sec_left"].round()

    # Fill lineup spots that have only a raw name
    names, aliases = name_lookup(pbp_path), load_aliases(gender, season)
    for side in ("home", "away"):
        for clean, raw in zip(LINEUP_COLS[side], LINEUP_RAW[side]):
            gap = p[clean].isna() & p[raw].notna()
            p[clean] = p[clean].astype(object)
            p.loc[gap, clean] = [names.get(k) for k in zip(p.loc[gap, side], p.loc[gap, raw])]
            p[clean] = use_aliases(p[side], p[clean], aliases)

    # Match each charted shot to its play: same game, period, clock, team, value, make/miss.
    # Ties (two shots in the same second) are paired in order.
    key = ["contest_id", "period", "sec_left", "made", "team_id", "point_value"]
    for d in (s, p):
        d["contest_id"] = d["contest_id"].astype(str)
        d["n"] = d.groupby(key).cumcount()
    p = p.drop(columns=["clock", "event_result", "shot_value", "event_team"])
    j = s.merge(p, on=key + ["n"], how="left", indicator=True)
    j = fill_shooters(j, names)
    j["shooter_clean_name"] = use_aliases(j["team_id"], j["shooter_clean_name"], aliases)

    d = j["event_description"].fillna("")
    play = d.str.extract(r",\s*([23]pt\s+\w+)\s*([^ ]*;)?", expand=True)
    out = pd.DataFrame({
        "season": season,
        "gender": gender,
        "game_id": j["contest_id"],
        "period": j["period"].astype("int8"),
        "sec_left": j["sec_left"].astype("int16"),
        "team": j["team_id"],
        "shooter": j["shooter_clean_name"],
        "shooter_id": j["shooter_player_id"],
        "x": j["shot_x"].astype("float32"),
        "y": j["shot_y"].astype("float32"),
        "dist_ft": j["dist_ft"].astype("float32"),
        "made": j["made"].astype(bool),
        "points": j["point_value"].astype("int8"),
        "shot_desc": play[0].str.replace(r"^[23]pt\s+", "", regex=True),
        "play_desc": d.str.replace(r"^[^,]*,\s*", "", regex=True).str.replace(r"\s+(made|missed).*$", "", regex=True),
        "assister": d.str.extract(r"made - (.+?), assist", expand=False),
        "pbp_matched": j["_merge"] == "both",
    })
    out["assister"] = use_aliases(out["team"], out["assister"], aliases)
    for col, tag in TAGS.items():
        out[col] = d.str.contains(tag, regex=False)
    out["assisted"] = out["assister"].notna()

    # Lineups from the shooting team's point of view
    is_home = j["team_id"] == j["home"]
    home5 = j[LINEUP_COLS["home"]].fillna("").apply(lambda r: "|".join(sorted(x for x in r if x)), axis=1)
    away5 = j[LINEUP_COLS["away"]].fillna("").apply(lambda r: "|".join(sorted(x for x in r if x)), axis=1)
    out["team_lineup"] = np.where(is_home, home5, away5)
    out["opp_lineup"] = np.where(is_home, away5, home5)
    for c in ("team_lineup", "opp_lineup"):
        out[c] = out[c].where(out[c].str.count(r"\|") == 4)  # keep full 5-man lineups only

    for c in ("game_id", "team", "shooter", "shooter_id", "shot_desc", "play_desc",
              "assister", "team_lineup", "opp_lineup"):
        out[c] = out[c].astype("category")
    return out


# ---------------------------------------------------------------- main
def build(gender, season, refresh=False):
    print(f"{gender} {season}", flush=True)
    started = time.time()
    shots_raw = pd.read_parquet(fetch("shots", gender, season, refresh))
    shots_raw["contest_id"] = shots_raw["contest_id"].astype(str)
    pbp_path = fetch("pbp", gender, season, refresh)
    pbp_ids = pd.read_parquet(pbp_path, columns=["contest_id", "espn_game_id"]).drop_duplicates("contest_id")
    pbp_ids["contest_id"] = pbp_ids["contest_id"].astype(str)
    if refresh:
        fetch("schedule", gender, season, True)
        fetch("espn_schedule", gender, season, True)

    games = build_games(gender, season, shots_raw, pbp_ids)
    shots = build_shots(gender, season, shots_raw, pbp_path)

    # Add opponent and game info to each shot
    g = games[["game_id", "team", "opponent", "game_date", "location", "quad"]]
    shots = shots.merge(g.astype({"game_id": str}), on=["game_id", "team"], how="left")
    for c in ("game_id", "team", "opponent", "location", "quad"):
        shots[c] = shots[c].astype("category")

    check(games, shots)
    OUT.mkdir(exist_ok=True)
    # Build time goes in each file's metadata so the app can show when data was updated
    stamp = {b"built_at": pd.Timestamp.now(tz="UTC").isoformat().encode()}

    def with_stamp(df):
        t = pa.Table.from_pandas(df, preserve_index=False)
        return t.replace_schema_metadata({**(t.schema.metadata or {}), **stamp})

    pq.write_table(with_stamp(games), OUT / f"games_{gender}_{season}.parquet", compression="zstd")

    # Sorted by team and split into small row groups, with plain text columns, so the
    # app can read one team without loading the whole season into memory.
    shots = shots.sort_values(["team", "game_date", "period", "sec_left"],
                              ascending=[True, True, True, False]).reset_index(drop=True)
    for c in shots.select_dtypes("category").columns:
        shots[c] = shots[c].astype(object).where(shots[c].notna(), None)
    pq.write_table(with_stamp(shots),
                   OUT / f"shots_{gender}_{season}.parquet",
                   row_group_size=20_000, compression="zstd")
    print(f"  done in {time.time() - started:.0f}s", flush=True)


def check(games, shots):
    """Stop the build if the output looks wrong, so bad data never replaces good data."""
    n_games = games["game_id"].nunique()
    match = shots["pbp_matched"].mean()
    print(f"  {n_games:,} games, {len(shots):,} shots, {match:.1%} matched to play-by-play, "
          f"{shots['team_lineup'].notna().mean():.1%} with lineups, "
          f"{shots['shooter'].isna().sum():,} without a shooter, "
          f"{(games['location'] == 'Neutral').mean():.1%} of team-games neutral")
    assert n_games > 100, "too few games"
    assert match > 0.90, "play-by-play match rate dropped"
    assert shots["opponent"].notna().mean() > 0.97, "shots missing game info"
    assert shots["x"].notna().all(), "shots missing location"
    assert shots["shooter"].isna().mean() < 0.02, "too many shots without a shooter"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--genders", nargs="+", default=["mbb", "wbb"])
    ap.add_argument("--refresh", action="store_true", help="re-download source files")
    a = ap.parse_args()
    for season in a.seasons:
        for gender in a.genders:
            build(gender, season, a.refresh)
