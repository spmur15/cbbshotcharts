# cbbshotcharts data pipeline

```
raw/                         inputs you maintain (committed to git)
  net/NET_mensWomensSelectionSunday_22-26.csv
  net/Mens_NET27.xlsx        current season, replace when you download a newer one
  net/Womens_NET27.xlsx
  location_overrides.csv     fixes for home / away / neutral
scripts/
  build_data.py              builds data/*.parquet from the SportsDataverse archive
  check_quads.py             checks game locations against the NET team sheets
.github/workflows/update-data.yml   rebuilds the current season every morning
data/                        output, uploaded to the "data" Release (not committed)
.cache/                      downloaded source files (not committed)
```

## Output files (one pair per gender and season)

`shots_{mbb|wbb}_{season}.parquet`: one row per field goal attempt, both teams.

| column | meaning |
|---|---|
| game_id, game_date, team, opponent, location, quad | game info from the shooting team's side |
| period, sec_left | period (halves for men, quarters for women) and seconds left in it |
| shooter, shooter_id, assister, assisted | players |
| x, y, dist_ft | feet from the hoop; hoop at (0, 0), x across the court, y toward half court |
| made, points | result and shot value (2 or 3) |
| shot_desc | jumpshot, layup, drivinglayup, pullupjumpshot, dunk, floatingjumpshot, ... |
| play_desc | NCAA play text, e.g. `2pt drivinglayup fromturnover;pointsinthepaint;` |
| fastbreak, second_chance, from_turnover, in_paint, blocked | tags from the play text |
| team_lineup, opp_lineup | five players on court, sorted and joined with `|` |
| pbp_matched | False for the ~3-5% of shots that couldn't be matched to a play |

`games_{mbb|wbb}_{season}.parquet`: one row per team per game, with location,
scores, both teams' NET ranks, quad, and whether each team is Division I.

Season is the year the season ends: 2027 = 2026-27.

## Commands

```bash
pip install -r requirements-build.txt
python scripts/build_data.py --seasons 2022 2023 2024 2025 2026   # past seasons, once
python scripts/build_data.py --seasons 2027 --refresh             # current season
python scripts/check_quads.py                                     # location check
```

## One-time GitHub setup

1. Create the Release and upload everything (needs the GitHub CLI, `gh auth login` first):
   ```bash
   gh release create data --title "Shot data" --notes "Built by scripts/build_data.py"
   gh release upload data data/*.parquet
   ```
   Files are then at
   `https://github.com/spmur15/cbbshotcharts/releases/download/data/shots_mbb_2026.parquet`.
2. Render: Settings > Deploy Hook, copy the URL. GitHub: Settings > Secrets and
   variables > Actions > New repository secret, name `RENDER_DEPLOY_HOOK`.
3. Add `data/` and `.cache/` to `.gitignore`.
4. Each November: change `SEASON` in the workflow and add the new NET files.
   Public repos with no commits for 60 days have their schedules turned off, so
   check the Actions tab if updates stop.
