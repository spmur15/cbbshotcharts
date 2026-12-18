"""
Check game locations by comparing quad counts built from data/games_*.parquet
with the quad records on the NCAA team sheets in the NET file.

For each team whose counts don't match, it looks for a single game whose
location, if changed, would make the counts match, and prints it as a
suggested line for raw/location_overrides.csv. Review suggestions before
adding them: a mismatch can also come from a game missing in the data.

Usage: python scripts/check_quads.py --seasons 2022 2023 2024 2025 2026
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_data import NET_NAME, ROOT, quad  # noqa: E402

QUADS = ["Q1", "Q2", "Q3", "Q4"]
SELECTION_SUNDAY = {2022: "2022-03-13", 2023: "2023-03-12", 2024: "2024-03-17",
                    2025: "2025-03-16", 2026: "2026-03-15"}


def sheet_counts(gender, season):
    net = pd.read_csv(ROOT / "raw" / "net" / "NET_mensWomensSelectionSunday_22-26.csv")
    net = net[(net["year"] == season) & (net["type"] == NET_NAME[gender])].copy()
    net["team"] = net["Team"].str.replace(r"\(AQ\)$", "", regex=True).str.strip()
    out = pd.DataFrame(index=net["team"])
    has_q = any(c in net and net[c].notna().any() for c in ("Q1", "Quadrant1"))
    if not has_q:
        return None
    for i, q in enumerate(QUADS, 1):
        col = net[q] if q in net else pd.Series(index=net.index, dtype=object)
        if f"Quadrant{i}" in net:  # older files use Quadrant1..4
            col = col.fillna(net[f"Quadrant{i}"])
        out[q] = [sum(map(int, s.split("-"))) for s in col]
    wl = net["WL"] if "WL" in net else pd.Series(index=net.index, dtype=object)
    if "DivIWL" in net:
        wl = wl.fillna(net["DivIWL"])
    out["games"] = [sum(map(int, s.split("-"))) for s in wl]
    return out


def counts(games):
    q = games["quad"].replace({"Q1A": "Q1", "Q1B": "Q1"})
    return games.assign(q=q).groupby(["team", "q"]).size().unstack(fill_value=0).reindex(columns=QUADS, fill_value=0)


def check(gender, season):
    games = pd.read_parquet(ROOT / "data" / f"games_{gender}_{season}.parquet")
    sheet = sheet_counts(gender, season)
    if sheet is None:
        print(f"\n{gender} {season}: NET file has no quad records, skipping")
        return
    games = games[games["team_d1"] & games["opp_d1"]]
    # The NET file may be a Selection Sunday or an end-of-season snapshot; use whichever fits
    best = None
    for label, cut in (("through Selection Sunday", SELECTION_SUNDAY.get(season)), ("full season", None)):
        g = games if cut is None else games[games["game_date"] <= cut]
        jj = counts(g).join(sheet, rsuffix="_sheet", how="inner")
        n = (jj[QUADS].sum(axis=1) == jj["games"]).sum()
        if best is None or n > best[0]:
            best = (n, label, g, jj)
    _, label, games, j = best
    same_gp = j[QUADS].sum(axis=1) == j["games"]
    ok = (j[QUADS].values == j[[q + "_sheet" for q in QUADS]].values).all(axis=1)
    print(f"\n{gender} {season} ({label}): quad counts match for {ok.sum()}/{len(j)} teams "
          f"({(~same_gp).sum()} teams have a different number of games in the data)")

    # Suggest fixes: flip one game between neutral and non-neutral, and keep it
    # only if that makes BOTH teams' counts match the team sheets.
    target = {t: j.loc[t, [q + "_sheet" for q in QUADS]].values for t in j.index}
    bad = set(j.index[same_gp & ~ok])

    def matches(team, gm):
        c = counts(gm[gm["team"] == team]).reindex([team], fill_value=0)[QUADS].values[0]
        return (c == target[team]).all()

    fixes, fixed = [], set()
    for gid, gg in games[games["team"].isin(bad)].groupby("game_id"):
        pair = games[games["game_id"] == gid]
        teams = set(pair["team"])
        if len(pair) != 2 or not teams <= bad:
            continue
        gm = games[games["team"].isin(teams)].copy()
        home = pair[pair["location"] != "Away"].iloc[0]  # NCAA's listed home team row
        for i, r in pair.iterrows():
            if r["location"] == "Neutral":
                new = "Home" if r["team"] == home["team"] else "Away"
            else:
                new = "Neutral"
            gm.loc[i, "quad"] = quad(r["opp_net"], new, gender)
        if all(matches(t, gm) for t in teams):
            loc = "home" if pair["location"].iloc[0] == "Neutral" else "neutral"
            away = pair.loc[pair["team"] != home["team"], "team"].iloc[0]
            fixes.append(f"{season},{gender},{home['game_date'].date()},{home['team']},{away},{loc}")
            fixed |= teams
    if fixes:
        print("  suggested lines for raw/location_overrides.csv (fix both teams):")
        for f in sorted(fixes):
            print("    " + f)
    rest = sorted(bad - fixed)
    if rest:
        print("  still not matching (check by hand): " + "; ".join(rest))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", default=[2022, 2023, 2024, 2025, 2026])
    ap.add_argument("--genders", nargs="+", default=["mbb", "wbb"])
    a = ap.parse_args()
    for s in a.seasons:
        for g in a.genders:
            check(g, s)
