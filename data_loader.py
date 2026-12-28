"""
Loads shot data for the app from the files built by scripts/build_data.py.

Files are read from the local data/ folder if it exists (handy when running
the app on your own computer), otherwise downloaded from the GitHub Release
and kept in a local cache. The current season's files are re-downloaded every
few hours so the app picks up the morning update even without a redeploy.

load_team_data() returns a DataFrame in the same shape the app used with the
old per-team CSVs, so the chart code doesn't need to change.
"""

import os
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# Arrow's default allocator holds on to freed memory; the system one gives it back,
# which keeps the app well under Render's 512 MB limit.
pa.set_memory_pool(pa.system_memory_pool())

RELEASE_URL = os.environ.get(
    "DATA_URL", "https://github.com/spmur15/cbbshotcharts/releases/download/data"
)
LOCAL_DATA = Path(__file__).resolve().parent / "data"
CACHE_DIR = Path(os.environ.get("DATA_CACHE_DIR", "/tmp/cbb_data"))

# Newest first. Season = the year the season ends (2027 = 2026-27).
SEASONS = [2027, 2026, 2025, 2024, 2023, 2022]
CURRENT_SEASON = SEASONS[0]
REFRESH_HOURS = 6

GENDERS = {"mbb": "Men's", "wbb": "Women's"}

PERIOD_LABELS = {
    "mbb": {1: "1st Half", 2: "2nd Half", 3: "1st OT", 4: "2nd OT", 5: "3rd OT", 6: "4th OT", 7: "5th OT"},
    "wbb": {1: "1st Qtr", 2: "2nd Qtr", 3: "3rd Qtr", 4: "4th Qtr", 5: "1st OT", 6: "2nd OT",
            7: "3rd OT", 8: "4th OT"},
}

QUAD_OPTIONS = {"mbb": ["Q1A", "Q1B", "Q2", "Q3", "Q4"], "wbb": ["Q1", "Q2", "Q3", "Q4"]}


def season_label(season):
    return f"{season - 1}-{str(season)[2:]}"


def season_dates(season):
    """First and last possible game dates for a season."""
    return pd.Timestamp(season - 1, 11, 1), pd.Timestamp(season, 4, 10)


# ---------------------------------------------------------------- files
def _path(kind, gender, season):
    """Return a local path for one data file, downloading it if needed."""
    name = f"{kind}_{gender}_{season}.parquet"
    local = LOCAL_DATA / name
    if local.exists():
        return local

    path = CACHE_DIR / name
    stale = (
        season == CURRENT_SEASON
        and path.exists()
        and time.time() - path.stat().st_mtime > REFRESH_HOURS * 3600
    )
    if path.exists() and not stale:
        return path

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    try:
        urllib.request.urlretrieve(f"{RELEASE_URL}/{name}", tmp)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        if not path.exists():  # no older copy to fall back on
            raise
        path.touch()  # keep using the older copy; try again later
    return path


def _version(path):
    """Changes when a file is replaced, so cached results refresh too."""
    return path.stat().st_mtime


# ---------------------------------------------------------------- games
@lru_cache(maxsize=16)
def _games(gender, season, version):
    return pd.read_parquet(_path("games", gender, season))


def games(gender, season):
    path = _path("games", gender, season)
    return _games(gender, season, _version(path))


@lru_cache(maxsize=16)
def _teams(gender, season, version):
    col = pq.read_table(_path("shots", gender, season), columns=["team"]).column("team")
    with_shots = set(pc.unique(col.cast(pa.string())).to_pylist())
    g = games(gender, season)
    d1 = set(g.loc[g["team_d1"], "team"])
    return sorted(d1 & with_shots)


def team_list(gender, season):
    """Division I teams with shot data for this season."""
    return _teams(gender, season, _version(_path("shots", gender, season)))


@lru_cache(maxsize=16)
def _status(gender, season, version):
    path = _path("games", gender, season)
    meta = pq.read_schema(path).metadata or {}
    built = meta.get(b"built_at")
    built_at = pd.Timestamp(built.decode()) if built else None
    last_game = pd.to_datetime(games(gender, season)["game_date"]).max()
    return built_at, last_game


def data_status(gender, season):
    """(time the files were built, or None for older files; date of the latest game)."""
    return _status(gender, season, _version(_path("games", gender, season)))


# ---------------------------------------------------------------- league averages
@lru_cache(maxsize=16)
def _avg_bands(gender, season, version):
    s = pd.read_parquet(_path("shots", gender, season), columns=["dist_ft", "made", "points"])
    two = s[s["points"] == 2]

    def fg(mask):
        return float(two.loc[mask, "made"].mean())

    return [
        (0, 6, fg(two["dist_ft"] < 6)),
        (6, 13, fg((two["dist_ft"] >= 6) & (two["dist_ft"] < 13))),
        (13, 22.25, fg(two["dist_ft"] >= 13)),
        (22.1, 50, float(s.loc[s["points"] == 3, "made"].mean())),
    ]


@lru_cache(maxsize=32)
def _zone_averages(gender, season, rim_ft, paint_ft, version):
    s = pd.read_parquet(_path("shots", gender, season), columns=["x", "y", "made", "points"])
    dist = np.hypot(s["x"], s["y"])
    two = s["points"] == 2
    masks = {
        "paint": two & (dist <= rim_ft),
        "short_mid": two & (dist > rim_ft) & (dist <= paint_ft),
        "mid": two & (dist > paint_ft),
        "three": s["points"] == 3,
    }
    return {fam: float(s.loc[m, "made"].mean()) for fam, m in masks.items()}


def zone_averages(gender, season, rim_ft, paint_ft):
    """League FG% for the zone chart's shot families (rim, short mid, long mid, three)."""
    return _zone_averages(gender, season, rim_ft, paint_ft,
                          _version(_path("shots", gender, season)))


def avg_bands(gender, season):
    """League FG% by distance band, for coloring the hexagon chart."""
    return _avg_bands(gender, season, _version(_path("shots", gender, season)))


# ---------------------------------------------------------------- team data
def _read_team_rows(path, team):
    """Rows where the team shot or was the opponent, read one row group at a time
    so memory stays low (a whole season would take a few hundred MB)."""
    pf = pq.ParquetFile(path)
    parts = []
    for i in range(pf.metadata.num_row_groups):
        keys = pf.read_row_group(i, columns=["team", "opponent"])
        mask = pc.or_kleene(
            pc.equal(keys.column("team").cast(pa.string()), team),
            pc.equal(keys.column("opponent").cast(pa.string()), team),
        )
        mask = pc.fill_null(mask, False)
        if pc.any(mask).as_py():
            parts.append(pf.read_row_group(i).filter(mask))
    if not parts:
        return pf.schema_arrow.empty_table().to_pandas()
    return pa.concat_tables(parts, promote_options="default").to_pandas()


@lru_cache(maxsize=12)
def _team_data(team, gender, season, version):
    path = _path("shots", gender, season)
    s = _read_team_rows(path, team)
    for c in s.select_dtypes("category").columns:
        s[c] = s[c].astype(object)

    offense = (s["team"] == team).to_numpy()
    made = s["made"].to_numpy()

    # The selected team's five on the floor, for both its shots and opponents' shots
    five = np.where(offense, s["team_lineup"], s["opp_lineup"])
    lineup = pd.Series(five, index=s.index).map(
        lambda v: tuple(v.split("|")) if isinstance(v, str) else np.nan
    )

    labels = PERIOD_LABELS[gender]
    df = pd.DataFrame({
        "shot_id": np.arange(len(s)),
        "game_id": s["game_id"].astype(str),
        "game_date": pd.to_datetime(s["game_date"]),
        "team_name": s["team"],
        "shooter": s["shooter"],
        "period": s["period"].map(labels).fillna("OT"),
        "period_num": s["period"].astype(int),
        "made": made.astype(int),
        "result": np.where(made, "made", "missed"),
        "shot_range": np.where(s["points"] == 3, "3pt",
                               np.where(s["in_paint"], "paint", "mid-range")),
        "assisted": s["assisted"].astype(bool),
        "event_type": s["play_desc"],
        # App court coordinates: hoop at (0, 0), x toward half court (negative), y across
        "x_plot": -s["y"].astype(float),
        "y_plot": -s["x"].astype(float),
        "offense_defense": np.where(offense, "Offense", "Defense"),
        "lineup": lineup,
    })

    # Game info from the selected team's side
    g = games(gender, season)
    g = g.loc[g["team"] == team, ["game_id", "opponent", "location", "quad", "opp_d1"]]
    g = g.rename(columns={"location": "loc", "quad": "Quad"})
    g["game_id"] = g["game_id"].astype(str)
    df = df.merge(g, on="game_id", how="left")
    df["nond1"] = df["opp_d1"].eq(False)
    df = df.drop(columns="opp_d1")
    return df


def load_team_data(team, gender="mbb", season=CURRENT_SEASON):
    path = _path("shots", gender, season)
    return _team_data(team, gender, season, _version(path)).copy()
