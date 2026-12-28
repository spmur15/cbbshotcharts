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


# ---------------------------------------------------------------- shots
def build_shots(gender, season, shots_raw, pbp_path):
    s = shots_raw[shots_raw["point_value"].isin([2, 3])].copy()

    cols = (["contest_id", "period", "clock", "event_description", "event_result",
             "shot_value", "event_team"] + LINEUP_COLS["home"] + LINEUP_COLS["away"] + ["home", "away"])
    p = pd.read_parquet(pbp_path, columns=cols, filters=[("shot_value", "in", [2, 3])])
    desc = p["event_description"].fillna("")
    p = p[p["event_result"].isin(["made", "missed"]) & ~desc.str.contains("freethrow", case=False)].copy()

    mmss = p["clock"].str.split(":", expand=True).astype(float)
    p["sec_left"] = (mmss[0] * 60 + mmss[1]).round()
    p["made"] = p["event_result"] == "made"
    p["team_id"] = p["event_team"]
    p["point_value"] = p["shot_value"].astype(int)
    s["sec_left"] = s["sec_left"].round()

    # Match each charted shot to its play: same game, period, clock, team, value, make/miss.
    # Ties (two shots in the same second) are paired in order.
    key = ["contest_id", "period", "sec_left", "made", "team_id", "point_value"]
    for d in (s, p):
        d["contest_id"] = d["contest_id"].astype(str)
        d["n"] = d.groupby(key).cumcount()
    p = p.drop(columns=["clock", "event_result", "shot_value", "event_team"])
    j = s.merge(p, on=key + ["n"], how="left", indicator=True)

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
          f"{(games['location'] == 'Neutral').mean():.1%} of team-games neutral")
    assert n_games > 100, "too few games"
    assert match > 0.90, "play-by-play match rate dropped"
    assert shots["opponent"].notna().mean() > 0.97, "shots missing game info"
    assert shots["x"].notna().all(), "shots missing location"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--genders", nargs="+", default=["mbb", "wbb"])
    ap.add_argument("--refresh", action="store_true", help="re-download source files")
    a = ap.parse_args()
    for season in a.seasons:
        for gender in a.genders:
            build(gender, season, a.refresh)
