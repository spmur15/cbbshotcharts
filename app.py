import os
# Use the system allocator for Arrow (set before pandas loads it) so memory freed after
# reading a season goes back to the OS. Keeps the app under Render's 512 MB limit.
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, ctx
import re
import dash_bootstrap_components as dbc
import numpy as np
from plotly.colors import sample_colorscale
from datetime import date
import data_loader as dl
import warnings
warnings.filterwarnings("ignore")

# ==================================================
# GLOBAL THEME
# ==================================================

THEME = {
    # ---- Base colors ----
    "bg_app": "#121212",
    "bg_panel": "#1a1d21",
    "bg_card": "#1f2328",
    "bg_chart": "#1f2328",
    "bg_dropdown": "#1f2328",

    # ---- Text ----
    "text_primary": "#eaeaea",
    "text_secondary": "#b0b0b0",
    "text_muted": "#888888",
    "text_inverse": "#000000",

    # ---- Accents ----
    "accent_primary": "#ffffff",
    "accent_secondary": "#bbbbbb",

    # ---- Borders / dividers ----
    "border_light": "#2a2a2a",
    "divider": "rgba(255,255,255,0.15)",

    # ---- Shadows ----
    "shadow_sm": "0 6px 16px rgba(0,0,0,0.7)",
    "shadow_md": "0 6px 18px rgba(0,0,0,0.85)",
    "shadow_lg": "0 10px 28px rgba(0,0,0,0.95)",

    # ---- Charts ----
    "court_line": "rgba(219, 219, 219, 0.5)",
    "make": "rgba(60,200,120,0.5)",
    "miss": "rgba(240,90,90,0.3)",

    # ---- Frequency bar ----
    "freq_bg": "#2a2a2a",
    "freq_colors": ["#6ddf8c", "#ffd166", "#6fa8ff", "#e36d6d"]
}

logo_path = r'currentSzn.csv'
LOGO_DF = pd.read_csv(logo_path)[['Team', 'Logo']]
LOGO_DF['Team'] = LOGO_DF['Team'].str.replace(' State$', ' St.', regex=True)
LOGO_DF['Team'] = LOGO_DF['Team'].str.replace('St. John\'s', 'St. John\'s (NY)', regex=True)
#color = sample_colorscale("RdYlGn", pct)[0]
#

# --------------------------------------------------
# Zone reconciliation maps (mid <-> three)
# --------------------------------------------------
THREE_TO_MID = {
    "Top 3": "Top Mid",
    "Left Wing 3": "Left Mid",
    "Right Wing 3": "Right Mid",
    "Left Corner 3": "Left Mid Low",
    "Right Corner 3": "Right Mid Low",
}

MID_TO_THREE = {v: k for k, v in THREE_TO_MID.items()}


COURT_LINE_COLOR = THEME["court_line"]
COURT_LINE_WIDTH = 3.5
HOOP_OPACITY = 0.3   # rim and backboard in the zone chart

COURT_SHADOW_COLOR = "rgba(0,0,0,0.18)"
COURT_SHADOW_OFFSET = 0.6

R_MAX = 25   # must match y-axis max in layout

team_p5 = [
    'Michigan', 'Duke', 'Gonzaga', 'Arizona', 'Iowa St.',
    'BYU', 'Vanderbilt', 'UConn', 'Purdue', 'Michigan St.',
    'Louisville', 'Nebraska', 'Illinois', 'Alabama', 'Houston',
    'Kansas', 'Georgia', 'Arkansas', 'Iowa', 'North Carolina',
    'Virginia', 'Florida', "Saint Mary's (CA)", "St. John's (NY)", 'Texas Tech',
    'Indiana', 'Kentucky', 'Clemson', 'Saint Louis', 'Utah St.',
    'Miami (FL)', 'LSU', 'Auburn', 'Villanova', 'Tennessee',
    'NC State', 'Southern California', 'Seton Hall', 'Boise St.', 'Tulsa',
    'SMU', 'UCLA', 'Butler', 'UCF', 'Yale',
    'McNeese', 'Colorado', 'Wake Forest', 'Ohio St.', 'Oklahoma',
    'Arizona St.', 'UC San Diego', 'Utah Valley', 'Colorado St.', 'Belmont',
    'Akron', 'Santa Clara', 'Virginia Tech', 'California', 'Wyoming',
    'Washington', 'VCU', 'New Mexico', 'George Mason', 'TCU',
    'Baylor', 'Notre Dame', 'Kansas St.', 'Texas', 'Wisconsin',
    'William & Mary', 'Oklahoma St.', 'Missouri', 'Northwestern', 'South Fla.',
    'Sam Houston', 'George Washington', 'Miami (OH)', 'Dayton', 'Richmond',
    'Texas A&M', 'Murray St.', 'San Diego St.', 'Pacific', 'Columbia',
    'Bowling Green', 'Illinois St.', 'UNI', 'Nevada', 'Hofstra',
    'Providence', 'Syracuse', 'UNCW', 'California Baptist', 'Wichita St.',
    'Davidson', 'Ole Miss', 'St. Bonaventure', 'West Virginia', 'ETSU',
    'Xavier', 'Winthrop', 'Rhode Island', 'Penn St.', 'Northern Colo.',
    'Fla. Atlantic', 'Mercer', 'Lipscomb', 'Stanford', 'Seattle U',
    'Idaho St.', 'Creighton', 'SFA', 'South Carolina', 'St. Thomas (MN)',
    'High Point', 'Hawaii', 'Marshall', 'San Francisco', 'Memphis',
    'Grand Canyon', 'Minnesota', 'Southern Ill.', 'UAB', 'Western Ky.',
    'Georgetown', 'Oregon', 'Cincinnati', 'New Mexico St.', 'North Dakota St.',
    'Florida St.', 'Mississippi St.', 'Middle Tenn.', 'UC Irvine', 'Siena',
    'Towson', 'Wright St.', 'Bradley', 'Idaho', 'UT Arlington',
    'Colgate', 'Troy', 'Austin Peay', 'Liberty', 'LMU (CA)',
    'Quinnipiac', 'DePaul', 'Utah', 'Cornell', 'Oakland',
    'Elon', 'Buffalo', 'Stony Brook', 'Youngstown St.', 'Kent St.',
    'Drake', 'South Dakota St.', 'Arkansas St.', 'Marist', 'Iona',
    'Toledo', 'Maryland', 'Robert Morris', 'Marquette', 'UC Santa Barbara',
    'Montana St.', 'Pittsburgh', 'Southern Miss.', 'South Alabama', 'Furman',
    'Fresno St.', 'UC Davis', 'Massachusetts', 'UTRGV', 'Weber St.',
    'Tarleton St.', 'FIU', 'UT Martin', 'Northern Ky.', 'Duquesne',
    'Boston College', 'Lindenwood', 'North Texas', 'Vermont', 'Central Conn. St.',
    'Portland St.', 'Indiana St.', 'Tennessee St.', 'Washington St.', 'Cal St. Fullerton',
    'LIU', 'Kennesaw St.', 'Eastern Mich.', 'Charlotte', 'A&M-Corpus Christi',
    'Ohio', 'USC Upstate', 'Rutgers', 'Oregon St.', 'Temple',
    'Tennessee Tech', 'Georgia Tech', 'Northeastern', 'James Madison', 'UNLV',
    'Navy', 'FGCU', 'Portland', 'Coastal Carolina', 'Southeast Mo. St.',
    'Cal Poly', 'Queens (NC)', 'UIC', 'Col. of Charleston', 'Charleston So.',
    'Abilene Christian', 'Fordham', 'Ga. Southern', 'Harvard', 'Louisiana Tech',
    'Montana', 'Green Bay', 'CSUN', 'Valparaiso', 'Monmouth',
    'North Ala.', 'Lamar University', 'Norfolk St.', 'Utah Tech', 'UC Riverside',
    'UNC Asheville', 'Penn', 'UIW', 'Rice', 'SIUE',
    'Alabama St.', "Saint Joseph's", 'Old Dominion', 'American', 'Central Ark.',
    'New Orleans', 'App State', 'Purdue Fort Wayne', 'Bethune-Cookman', 'East Texas A&M',
    'Wofford', 'Grambling', 'Milwaukee', 'San Jose St.', 'Brown',
    'Alabama A&M', 'Fairfield', 'Omaha', 'Presbyterian', 'Wagner',
    'Campbell', 'Denver', 'Dartmouth', 'Hampton', 'Sacred Heart',
    'Holy Cross', 'Northern Ariz.', 'Tulane', 'Eastern Wash.', 'Sacramento St.',
    'Samford', 'San Diego', 'Southern U.', 'West Ga.', 'Western Mich.',
    'South Dakota', 'Merrimack', 'La Salle', 'Houston Christian', 'Pepperdine',
    'Western Caro.', 'Texas St.', 'Bellarmine', 'Delaware', 'Oral Roberts',
    'UMBC', 'Le Moyne', 'N.C. A&T', 'Nicholls', 'Long Beach St.',
    'Detroit Mercy', 'Howard', 'UNC Greensboro', 'Jacksonville', 'Evansville',
    'UTEP', 'Missouri St.', 'Boston U.', 'Chattanooga', 'Eastern Ky.',
    'Southeastern La.', 'Drexel', 'Ark.-Pine Bluff', 'Morehead St.', 'Princeton',
    'Prairie View', 'Radford', 'Air Force', 'Jacksonville St.', 'Army West Point',
    'East Carolina', 'UTSA', 'Bucknell', 'Lehigh', "Saint Peter's",
    'Bryant', 'Northwestern St.', 'New Haven', 'IU Indy', 'NIU',
    'Manhattan', 'UMass Lowell', 'Southern Ind.', 'CSU Bakersfield', 'Mercyhurst',
    'Longwood', 'Chicago St.', "Mount St. Mary's", 'Central Mich.', 'North Dakota',
    'Alcorn', 'UAlbany', 'Canisius', 'Maine', 'New Hampshire',
    'Georgia St.', 'Eastern Ill.', 'VMI', 'North Florida', 'UMES',
    'Southern Utah', 'Stetson', 'Lafayette', 'Florida A&M', 'NJIT',
    'Texas Southern', 'Stonehill', 'Ball St.', 'Kansas City', 'Cleveland St.',
    'N.C. Central', 'ULM', 'Loyola Chicago', 'Little Rock', 'Loyola Maryland',
    'Jackson St.', 'Delaware St.', 'Western Ill.', 'Louisiana', 'FDU',
    'Niagara', 'Gardner-Webb', 'The Citadel', 'Morgan St.', 'Saint Francis',
    'Binghamton', 'South Carolina St.', 'Rider', 'Coppin St.', 'Mississippi Val.'
]

# ---- Zone geometry (feet, hoop-centered) ----
R_RIM = 6
R_PAINT = 13
R_PAINT_EDGE = R_PAINT
R_3 = 22.25
R_3_EDGE = R_3
R_MAX = 31.5

ZONE_DRAW_ORDER = [
    "Paint (Non-Rim)",
     "Paint (Non-Rim) Right",
     "Paint (Non-Rim) Middle",
     "Paint (Non-Rim) Left",
    "Left Baseline 2", "Right Baseline 2",
    "Top Mid", "Left Mid", "Right Mid",
    "Top 3", "Left Wing 3", "Right Wing 3", "Corner 3",
    "Rim"
]

ZONE_FAMILY = {
    # Rim / Paint
    "Rim": "paint",
    "Paint (Non-Rim)": "short_mid",

    "Paint (Non-Rim) Left": "short_mid",
    "Paint (Non-Rim) Middle": "short_mid",
    "Paint (Non-Rim) Right": "short_mid",

    # Midrange
    "Top Mid": "mid",
    "Left Mid": "mid",
    "Right Mid": "mid",
    "Left Mid Low": "mid",
    "Right Mid Low": "mid",

    # Threes
    "Top 3": "three",
    "Left Wing 3": "three",
    "Right Wing 3": "three",
    "Left Corner 3": "three",
    "Right Corner 3": "three",
}

ZONE_PCT_RANGES = {
    "three": (0.2, 0.50),   # 25% bad â†’ 40% good
    "short_mid":  (0.2, 0.65),
    "mid":   (0.2, 0.6),   # 35% bad â†’ 50% good
    "paint": (0.35, 0.7),   # 50% bad â†’ 70% good
}


def zone_pct_ranges(gender, season):
    """
    Color ranges for the zone chart, centered on the league average for this
    gender and season (average = middle of the color scale). Each range keeps
    the width of the defaults in ZONE_PCT_RANGES.
    """
    avgs = dl.zone_averages(gender, season, R_RIM, R_PAINT_EDGE)
    return {
        fam: (avgs[fam] - (hi - lo) / 2, avgs[fam] + (hi - lo) / 2)
        for fam, (lo, hi) in ZONE_PCT_RANGES.items()
    }

ANGLE_CORNER = 73     # degrees
ANGLE_WING = 28

def rotate_for_display(x, y):
    """
    Rotate coordinates so baseline is at the bottom.
    """
    return x,y

def polar_wedge(r0, r1, a0, a1, n=50):
    a_outer = np.linspace(np.radians(a0), np.radians(a1), n)

    x_outer = r1 * np.sin(a_outer)
    y_outer = r1 * np.cos(a_outer)

    # clip everything below baseline
    y_outer = np.maximum(y_outer, -5.25)

    a_inner = np.linspace(np.radians(a1), np.radians(a0), n)
    x_inner = r0 * np.sin(a_inner)
    y_inner = r0 * np.cos(a_inner)
    y_inner = np.maximum(y_inner, -5.25)

    x = np.concatenate([x_outer, x_inner])
    y = np.concatenate([y_outer, y_inner])

    path = f"M {x[0]:.3f},{y[0]:.3f} "
    for xi, yi in zip(x[1:], y[1:]):
        path += f"L {xi:.3f},{yi:.3f} "
    path += "Z"

    return path

def baseline_rect(x0, x1, y0=0, y1=R_PAINT_EDGE):
    return dict(
        type="rect",
        x0=x0, y0=y0,
        x1=x1, y1=y1,
        line=dict(width=0)
    )



# ----------------------------
# 3PT geometry (hoop-centered)
# ----------------------------
R_3PT = 22.175
BASELINE_X = 5.25
CORNER_Y = 15

theta_max = np.arccos(BASELINE_X / R_3PT)
thetas = np.linspace(-theta_max, theta_max, 500)

ARC_X = -R_3PT * (np.cos(thetas)*1.025)
ARC_Y = R_3PT * (np.sin(thetas)*1.025)

# ---- ASSUMED COLUMN NAMES ----
# Update these if needed
X_COL = "x"
Y_COL = "y"
MADE_COL = "made"              # 1/0 or True/False
PLAYER_COL = "shooter"
TEAM_COL = "team_name"
HALF_COL = "period"
OPP_COL = "opponent"
OFF_DEF_COL = "offense_defense"  # "Offense" / "Defense"




"""
REPLACEMENT ZONE SHAPES v3 — Straight parallel borders on corner zones.

Changes from v2:
  - Corner 3 outer boundary: R_MAX arc only from angle_boundary to ARC_TRANSITION_ANGLE,
    then a straight line parallel to the inner corner line from there to the baseline.
  - This makes both inner and outer borders straight and parallel in the corner region.

INSERT after polar_wedge() and baseline_rect(), REPLACING old ZONE_SHAPES blocks.
Requires: numpy as np, R_RIM, R_PAINT, R_3, R_MAX, BASELINE_X, ANGLE_CORNER, ANGLE_WING,
          and the polar_wedge() function already defined.
"""

# ---- 3PT corner geometry ----
CORNER_Y = np.sqrt(R_3**2 - BASELINE_X**2)        # ≈ 21.62 ft
ARC_TRANSITION_ANGLE = np.degrees(np.arctan2(CORNER_Y, BASELINE_X))  # ≈ 76.3°

# Outer straight line Y: where R_MAX arc is at the transition angle
# This ensures the straight outer line connects seamlessly to the arc
OUTER_CORNER_Y = R_MAX * np.sin(np.radians(ARC_TRANSITION_ANGLE))  # ≈ 30.6 ft

# X position where R_MAX arc reaches transition angle
_OUTER_X_AT_TRANSITION = -R_MAX * np.cos(np.radians(ARC_TRANSITION_ANGLE))  # ≈ -7.4 ft


def _arc_pts(r, a0_deg, a1_deg, n=50):
    """Arc points using assign_zone angle convention: a = atan2(y, -x)
    → x_plot = -r*cos(a), y_plot = r*sin(a)"""
    angles = np.linspace(np.radians(a0_deg), np.radians(a1_deg), n)
    return -r * np.cos(angles), r * np.sin(angles)


def _to_path(*xy_pairs):
    """Convert (x_array, y_array) pairs to SVG path with rotation applied.
    rotate_for_display(x, y) → (y, -x)"""
    xs = np.concatenate([p[0] for p in xy_pairs])
    ys = np.concatenate([p[1] for p in xy_pairs])
    dx, dy = ys, -xs
    path = f"M {dx[0]:.3f},{dy[0]:.3f}"
    for xi, yi in zip(dx[1:], dy[1:]):
        path += f" L {xi:.3f},{yi:.3f}"
    path += " Z"
    return path


def _build_corner_3(side, angle_boundary, n=50):
    """Corner 3 zone with parallel straight borders in the corner region.
    
    Outer boundary:
      - R_MAX arc from angle_boundary → ARC_TRANSITION_ANGLE
      - Straight line at y = ±OUTER_CORNER_Y from transition → baseline
    Inner boundary:
      - Straight line at y = ±CORNER_Y from baseline → transition
      - R_3 arc from ARC_TRANSITION_ANGLE → angle_boundary
    """
    if side == 'left':
        at = ARC_TRANSITION_ANGLE
        ab = angle_boundary
        
        # Outer: R_MAX arc from angle_boundary to transition angle
        seg1 = _arc_pts(R_MAX, ab, at, n)
        # Outer: straight line at y=OUTER_CORNER_Y from transition to baseline
        seg2_x = np.linspace(_OUTER_X_AT_TRANSITION, BASELINE_X, n // 3)
        seg2 = (seg2_x, np.full_like(seg2_x, OUTER_CORNER_Y))
        # Baseline: from outer straight down to inner straight
        seg3 = (np.full(5, BASELINE_X), np.linspace(OUTER_CORNER_Y, CORNER_Y, 5))
        # Inner: straight line at y=CORNER_Y from baseline back to transition
        seg4_x = np.linspace(BASELINE_X, -BASELINE_X, n // 3)
        seg4 = (seg4_x, np.full_like(seg4_x, CORNER_Y))
        # Inner: R_3 arc from transition back to angle_boundary
        seg5 = _arc_pts(R_3, at, ab, n // 2)
        
    else:  # right
        at = -ARC_TRANSITION_ANGLE
        ab = -angle_boundary
        
        seg1 = _arc_pts(R_MAX, ab, at, n)
        seg2_x = np.linspace(_OUTER_X_AT_TRANSITION, BASELINE_X, n // 3)
        seg2 = (seg2_x, np.full_like(seg2_x, -OUTER_CORNER_Y))
        seg3 = (np.full(5, BASELINE_X), np.linspace(-OUTER_CORNER_Y, -CORNER_Y, 5))
        seg4_x = np.linspace(BASELINE_X, -BASELINE_X, n // 3)
        seg4 = (seg4_x, np.full_like(seg4_x, -CORNER_Y))
        seg5 = _arc_pts(R_3, at, ab, n // 2)
    
    return _to_path(seg1, seg2, seg3, seg4, seg5)


def _build_mid_low(side, angle_boundary, n=50):
    """Mid-low zone: R_PAINT inside, 3PT line (arc + straight) outside."""
    paint_y_at_bl = np.sqrt(max(R_PAINT**2 - BASELINE_X**2, 0))
    
    if side == 'left':
        at = ARC_TRANSITION_ANGLE
        ab = angle_boundary
        paint_angle_bl = np.degrees(np.arctan2(paint_y_at_bl, -BASELINE_X))
        
        # Outer: R_3 arc from angle_boundary to transition
        seg1 = _arc_pts(R_3, ab, at, n // 2)
        # Outer: straight corner line from transition to baseline
        seg2_x = np.linspace(-BASELINE_X, BASELINE_X, n // 3)
        seg2 = (seg2_x, np.full_like(seg2_x, CORNER_Y))
        # Baseline: from corner Y down to paint edge
        seg3 = (np.full(5, BASELINE_X), np.linspace(CORNER_Y, paint_y_at_bl, 5))
        # Inner: paint arc from baseline angle back to angle_boundary
        seg4 = _arc_pts(R_PAINT, paint_angle_bl, ab, n // 2)
        
    else:  # right
        at = -ARC_TRANSITION_ANGLE
        ab = -angle_boundary
        paint_angle_bl = np.degrees(np.arctan2(-paint_y_at_bl, -BASELINE_X))
        
        seg1 = _arc_pts(R_3, ab, at, n // 2)
        seg2_x = np.linspace(-BASELINE_X, BASELINE_X, n // 3)
        seg2 = (seg2_x, np.full_like(seg2_x, -CORNER_Y))
        seg3 = (np.full(5, BASELINE_X), np.linspace(-CORNER_Y, -paint_y_at_bl, 5))
        seg4 = _arc_pts(R_PAINT, paint_angle_bl, ab, n // 2)
    
    return _to_path(seg1, seg2, seg3, seg4)


def _build_large_three(n=60):
    """Full 3PT ring with parallel straight corner borders."""
    at = ARC_TRANSITION_ANGLE
    
    # Outer: R_MAX arc from -transition to +transition (the curved top)
    seg1 = _arc_pts(R_MAX, -at, at, n)
    # Left: outer straight from transition to baseline
    seg2_x = np.linspace(_OUTER_X_AT_TRANSITION, BASELINE_X, 15)
    seg2 = (seg2_x, np.full_like(seg2_x, OUTER_CORNER_Y))
    # Left baseline: outer down to inner
    seg3 = (np.full(3, BASELINE_X), np.linspace(OUTER_CORNER_Y, CORNER_Y, 3))
    # Left inner straight from baseline to transition
    seg4_x = np.linspace(BASELINE_X, -BASELINE_X, 15)
    seg4 = (seg4_x, np.full_like(seg4_x, CORNER_Y))
    # Inner: R_3 arc from +transition around to -transition
    seg5 = _arc_pts(R_3, at, -at, n)
    # Right inner straight from transition to baseline
    seg6_x = np.linspace(-BASELINE_X, BASELINE_X, 15)
    seg6 = (seg6_x, np.full_like(seg6_x, -CORNER_Y))
    # Right baseline: inner up to outer
    seg7 = (np.full(3, BASELINE_X), np.linspace(-CORNER_Y, -OUTER_CORNER_Y, 3))
    # Right outer straight from baseline to transition
    seg8_x = np.linspace(BASELINE_X, _OUTER_X_AT_TRANSITION, 15)
    seg8 = (seg8_x, np.full_like(seg8_x, -OUTER_CORNER_Y))
    
    return _to_path(seg1, seg2, seg3, seg4, seg5, seg6, seg7, seg8)


def _build_large_midrange(n=60):
    """Full midrange ring: 3PT line outside, paint inside, with straight corners."""
    paint_y_bl = np.sqrt(max(R_PAINT**2 - BASELINE_X**2, 0))
    paint_angle_pos = np.degrees(np.arctan2(paint_y_bl, -BASELINE_X))
    paint_angle_neg = np.degrees(np.arctan2(-paint_y_bl, -BASELINE_X))
    at = ARC_TRANSITION_ANGLE
    
    # Outer: R_3 arc from -transition around to +transition
    seg1 = _arc_pts(R_3, -at, at, n)
    # Left corner straight from arc to baseline
    seg2_x = np.linspace(-BASELINE_X, BASELINE_X, 15)
    seg2 = (seg2_x, np.full_like(seg2_x, CORNER_Y))
    # Left baseline: from corner Y down to paint edge
    seg3 = (np.full(3, BASELINE_X), np.linspace(CORNER_Y, paint_y_bl, 3))
    # Inner: paint arc from left baseline around to right baseline
    seg4 = _arc_pts(R_PAINT, paint_angle_pos, paint_angle_neg, n)
    # Right baseline: from paint edge down to corner Y
    seg5 = (np.full(3, BASELINE_X), np.linspace(-paint_y_bl, -CORNER_Y, 3))
    # Right corner straight from baseline to arc
    seg6_x = np.linspace(BASELINE_X, -BASELINE_X, 15)
    seg6 = (seg6_x, np.full_like(seg6_x, -CORNER_Y))
    
    return _to_path(seg1, seg2, seg3, seg4, seg5, seg6)


# ====================================================================
# SMALL ZONES (14 zones)
# ====================================================================
ZONE_SHAPES_SMALL = {
    "Rim": dict(type="circle", x0=-R_RIM, y0=-R_RIM, x1=R_RIM, y1=R_RIM,
                line=dict(width=0)),
    "Paint (Non-Rim) Left": dict(type="path",
        path=polar_wedge(R_RIM, R_PAINT, 45, 180), line=dict(width=3)),
    "Paint (Non-Rim) Middle": dict(type="path",
        path=polar_wedge(R_RIM, R_PAINT, -45, 45), line=dict(width=3)),
    "Paint (Non-Rim) Right": dict(type="path",
        path=polar_wedge(R_RIM, R_PAINT, -45, -180), line=dict(width=3)),
    "Top Mid": dict(type="path",
        path=polar_wedge(R_PAINT, R_3, -ANGLE_WING, ANGLE_WING), line=dict(width=0)),
    "Left Mid": dict(type="path",
        path=polar_wedge(R_PAINT, R_3, ANGLE_WING, ANGLE_CORNER), line=dict(width=0)),
    "Right Mid": dict(type="path",
        path=polar_wedge(R_PAINT, R_3, -ANGLE_CORNER, -ANGLE_WING), line=dict(width=0)),
    "Left Mid Low": dict(type="path",
        path=_build_mid_low('left', ANGLE_CORNER), line=dict(width=0)),
    "Right Mid Low": dict(type="path",
        path=_build_mid_low('right', ANGLE_CORNER), line=dict(width=0)),
    "Top 3": dict(type="path",
        path=polar_wedge(R_3, R_MAX, -ANGLE_WING, ANGLE_WING), line=dict(width=0)),
    "Left Wing 3": dict(type="path",
        path=polar_wedge(R_3, R_MAX, ANGLE_WING, ANGLE_CORNER), line=dict(width=0)),
    "Right Wing 3": dict(type="path",
        path=polar_wedge(R_3, R_MAX, -ANGLE_CORNER, -ANGLE_WING), line=dict(width=0)),
    "Left Corner 3": dict(type="path",
        path=_build_corner_3('left', ANGLE_CORNER), line=dict(width=0)),
    "Right Corner 3": dict(type="path",
        path=_build_corner_3('right', ANGLE_CORNER), line=dict(width=0)),
}

ZONE_SHAPES = ZONE_SHAPES_SMALL


# ====================================================================
# MEDIUM ZONES (9 zones — ±45° boundaries)
# ====================================================================
ZONE_SHAPES_MEDIUM = {
    "Rim": dict(type="circle", x0=-R_RIM, y0=-R_RIM, x1=R_RIM, y1=R_RIM,
                line=dict(width=0)),
    "Paint": dict(type="path",
        path=polar_wedge(R_RIM, R_PAINT, -180, 180), line=dict(width=3)),
    # "Paint Left": dict(type="path",
    #     path=polar_wedge(R_RIM, R_PAINT, 0, 180), line=dict(width=3)),
    # "Paint Right": dict(type="path",
    #     path=polar_wedge(R_RIM, R_PAINT, -180, 0), line=dict(width=3)),
    "Mid Middle": dict(type="path",
        path=polar_wedge(R_PAINT, R_3, -45, 45), line=dict(width=0)),
    "Mid Left": dict(type="path",
        path=_build_mid_low('left', 45), line=dict(width=0)),
    "Mid Right": dict(type="path",
        path=_build_mid_low('right', 45), line=dict(width=0)),
    "3P Middle": dict(type="path",
        path=polar_wedge(R_3, R_MAX, -45, 45), line=dict(width=0)),
    "3P Left": dict(type="path",
        path=_build_corner_3('left', 45), line=dict(width=0)),
    "3P Right": dict(type="path",
        path=_build_corner_3('right', 45), line=dict(width=0)),
}


# ====================================================================
# LARGE ZONES (4 zones — full rings with straight corners)
# ====================================================================
ZONE_SHAPES_LARGE = {
    "Rim": dict(type="circle", x0=-R_RIM, y0=-R_RIM, x1=R_RIM, y1=R_RIM,
                line=dict(width=0)),
    "Paint": dict(type="path",
        path=polar_wedge(R_RIM, R_PAINT, -180, 180), line=dict(width=3)),
    "Midrange": dict(type="path",
        path=_build_large_midrange(), line=dict(width=0)),
    "Three": dict(type="path",
        path=_build_large_three(), line=dict(width=0)),
}
 
# ---- Zone families per size ----
ZONE_FAMILY_SMALL = ZONE_FAMILY  # alias
 
# ZONE_FAMILY_MEDIUM = {
#     "Rim": "paint",
#     "Paint Left": "short_mid", "Paint Right": "short_mid",
#     "Mid Left": "mid", "Mid Middle": "mid", "Mid Right": "mid",
#     "3P Left": "three", "3P Middle": "three", "3P Right": "three",
# }

ZONE_FAMILY_MEDIUM = {
    "Rim": "paint",
    "Paint":"short_mid",
    #"Paint Left": "short_mid",
    # "Paint Right": "short_mid",
    "Mid Left": "mid", "Mid Middle": "mid", "Mid Right": "mid",
    "3P Left": "three", "3P Middle": "three", "3P Right": "three",
}
 
ZONE_FAMILY_LARGE = {
    "Rim": "paint",
    "Paint": "short_mid",
    "Midrange": "mid",
    "Three": "three",
}


RIM_LABEL_XY = (0, -0.15)


def zone_label_xy(zone):
    if zone == "Rim":
        return RIM_LABEL_XY

    if zone == "Paint (Non-Rim)":
        return (0, 6.95)

    if zone == "Paint (Non-Rim) Right":
        return (-9,0)
    if zone == "Paint (Non-Rim) Middle":
        return (0, 8.75)
    if zone == "Paint (Non-Rim) Left":
        return (9, 0)

    if zone == "Top Mid":
        return (0, 17.5)
    if zone == "Left Mid":
        return (14, 11)
    if zone == "Right Mid":
        return (-14, 11)

    if zone == "Top 3":
        return (0, 26.5)
    if zone == "Left Wing 3":
        return (21.25, 15.75)
    if zone == "Right Wing 3":
        return (-21.25, 15.75)
    if zone == "Right Corner 3":
        return (-26.25, 1.75)  # âœ… SWAPPED: was (26.5, 2)
    if zone == "Left Corner 3":
        return (26.25, 1.75)   # âœ… SWAPPED: was (-26.5, 2)

    # âœ… NEW BASELINE ZONES - also swap these
    if zone == "Left Mid Low":
        return (17.5, 0)   # âœ… SWAPPED: was (-17.5, 0)
    if zone == "Right Mid Low":
        return (-17.5, 0)  # âœ… SWAPPED: was (17.5, 0)

    # Fallback (never crashes)
    return rotate_for_display(0, 0)
 
# ---- Label positions for medium zones ----
def zone_label_xy_medium(zone):
    positions = {
        "Rim": RIM_LABEL_XY,
        "Paint": (0, 8.75),
        #"Paint Left": (7.5, 3.5),
        #"Paint Right": (-7.5, 3.5),
        "Mid Left": (17, 5),
        "Mid Middle": (0, 17.5),
        "Mid Right": (-17, 5),
        "3P Left": (25, 8),
        "3P Middle": (0, 26.5),
        "3P Right": (-25, 8),
    }
    return positions.get(zone, (0, 0))
 
# ---- Label positions for large zones ----
def zone_label_xy_large(zone):
    positions = {
        "Rim": RIM_LABEL_XY,
        "Paint": (0, 9),
        "Midrange": (0, 17.5),
        "Three": (0, 26.5),
    }
    return positions.get(zone, (0, 0))
 
# ---- Reconciliation maps per size ----
THREE_TO_MID_SMALL = THREE_TO_MID   # alias for existing
MID_TO_THREE_SMALL = MID_TO_THREE   # alias for existing
 
THREE_TO_MID_MEDIUM = {
    "3P Left": "Mid Left",
    "3P Middle": "Mid Middle",
    "3P Right": "Mid Right",
}
MID_TO_THREE_MEDIUM = {v: k for k, v in THREE_TO_MID_MEDIUM.items()}
 
THREE_TO_MID_LARGE = {"Three": "Midrange"}
MID_TO_THREE_LARGE = {v: k for k, v in THREE_TO_MID_LARGE.items()}
 



# NCAA D1 average FG% by distance band (approximate 2024-25 season)
# Update with real numbers when available
NCAA_AVG_BY_BAND = [
    # (min_dist_ft, max_dist_ft, avg_fg_pct)
    (0,     6,    0.53),   # Rim / at-rim
    (6,    13,    0.42),   # Short paint (non-rim)
    (13,   22.25, 0.40),   # Long midrange
    (22.1, 50,    0.30),   # Three-point range
]


def ncaa_expected_fg(dist, bands=None):
    """Return the D1 average FG% for a given distance from hoop (ft)."""
    for lo, hi, avg in (bands or NCAA_AVG_BY_BAND):
        if lo <= dist < hi:
            return avg
    return 0.34


def _interp_diverging_color(t):
    """
    Interpolate a blue → white → red diverging colorscale.
    t ∈ [0, 1]  where 0 = full blue, 0.5 = white, 1.0 = full red.
    """
    colorscale = [
        (0.00, (30,   80, 180)),   # strong blue
        (0.20, (70,  130, 210)),   # medium blue
        (0.35, (140, 180, 230)),   # light blue
        (0.50, (240, 235, 230)),   # near-white / warm neutral
        (0.65, (230, 170, 140)),   # light salmon
        (0.80, (210, 100,  70)),   # medium red
        (1.00, (180,  30,  30)),   # strong red
    ]
    t = np.clip(t, 0.0, 1.0)
    for i in range(len(colorscale) - 1):
        t0, rgb0 = colorscale[i]
        t1, rgb1 = colorscale[i + 1]
        if t0 <= t <= t1:
            frac = (t - t0) / (t1 - t0) if t1 != t0 else 0
            r = rgb0[0] + frac * (rgb1[0] - rgb0[0])
            g = rgb0[1] + frac * (rgb1[1] - rgb0[1])
            b = rgb0[2] + frac * (rgb1[2] - rgb0[2])
            return f"rgba({int(r)},{int(g)},{int(b)},0.88)"
    last = colorscale[-1][1]
    return f"rgba({last[0]},{last[1]},{last[2]},0.88)"


def hex_color_from_diff(diff, max_diff=0.2):
    """
    Map FG% difference (team − NCAA avg) to blue→white→red.
      diff > 0 → above average → red
      diff < 0 → below average → blue
      diff == 0 → average       → white
    max_diff: saturation cap (±15 percentage points by default).
    """
    t = np.clip(diff / max_diff, -1.0, 1.0)
    t_01 = (t + 1.0) / 2.0   # rescale to [0, 1]
    return _interp_diverging_color(t_01)


def make_hex_grid(hex_size=1.5,
                  x_min=-30, x_max=5.25,
                  y_min=-25, y_max=25):
    """
    Generate pointy-top hexagonal grid centers in hoop-centered feet
    (PRE-rotation coordinate space) that tile perfectly as a honeycomb.
    
    For pointy-top hexagons:
      - row spacing (vertical):   hex_size * sqrt(3)
      - col spacing (horizontal): hex_size * 1.5
      - odd columns offset vertically by hex_size * sqrt(3) / 2
    """
    col_step = hex_size * 1.5
    row_step = hex_size * np.sqrt(3)
    half_row = row_step / 2.0

    centers = []
    col = 0
    x = x_min
    while x <= x_max + hex_size:
        # Odd columns shift up by half a row
        y_start = y_min + (half_row if (col % 2 == 1) else 0)
        y = y_start
        while y <= y_max + hex_size:
            centers.append((x, y))
            y += row_step
        x += col_step
        col += 1

    return np.array(centers)


def hexagon_path(cx, cy, size):
    """
    SVG path for a POINTY-TOP hexagon centered at (cx, cy).
    Pointy-top means vertices at 90°, 150°, 210°, 270°, 330°, 30°
    (i.e. rotated 30° from flat-top).
    
    This orientation tiles correctly with the column/row spacing
    in make_hex_grid.
    
    Coordinates should already be in ROTATED display space.
    """
    # Pointy-top: offset angles by 30° (π/6)
    angles = np.array([30, 90, 150, 210, 270, 330]) * np.pi / 180.0
    xs = cx + size * np.cos(angles)
    ys = cy + size * np.sin(angles)
    path = f"M {xs[0]:.3f},{ys[0]:.3f}"
    for x, y in zip(xs[1:], ys[1:]):
        path += f" L {x:.3f},{y:.3f}"
    path += " Z"
    return path


def bin_shots_to_hex(shot_x, shot_y, shot_made, hex_centers, hex_size):
    """
    Assign each shot to nearest hex center, aggregate stats.
    Returns DataFrame with: cx, cy, attempts, makes, fg_pct, avg_dist
    """
    cx = hex_centers[:, 0]
    cy = hex_centers[:, 1]

    results = {i: {"makes": 0, "attempts": 0, "sum_dist": 0.0}
               for i in range(len(hex_centers))}

    for sx, sy, made in zip(shot_x, shot_y, shot_made):
        dists_sq = (cx - sx)**2 + (cy - sy)**2
        nearest = np.argmin(dists_sq)

        # Only count if within ~1.3× hex radius
        if np.sqrt(dists_sq[nearest]) <= hex_size * 1.35:
            results[nearest]["attempts"] += 1
            results[nearest]["makes"]    += int(made)
            results[nearest]["sum_dist"] += np.sqrt(sx**2 + sy**2)

    rows = []
    for i, data in results.items():
        if data["attempts"] > 0:
            att = data["attempts"]
            rows.append({
                "cx":       cx[i],
                "cy":       cy[i],
                "attempts": att,
                "makes":    data["makes"],
                "fg_pct":   data["makes"] / att,
                "avg_dist": data["sum_dist"] / att,
            })

    return pd.DataFrame(rows)


def add_hex_legend(fig, THEME):
    """Annotate the chart with a small blue→red color legend."""
    legend_text = (
        "<span style='font-size:11px; font-family:Funnel Display;'>"
        "<span style='color:rgb(30,80,180)'>⬢</span> "
        "<span style='color:rgb(70,130,210)'>⬢</span> "
        "<span style='color:rgb(140,180,230)'>⬢</span> "
        "<span style='color:rgb(240,235,230)'>⬢</span> "
        "<span style='color:rgb(230,170,140)'>⬢</span> "
        "<span style='color:rgb(210,100,70)'>⬢</span> "
        "<span style='color:rgb(180,30,30)'>⬢</span>"
        "<br>"
        "<span style='color:rgb(100,130,180)'>Below Avg</span>"
        "        "
        "<span style='color:rgb(190,80,60)'>Above Avg</span>"
        "</span>"
    )
    fig.add_annotation(
        x=0.02, y=0.98,
        xref="paper", yref="paper",
        text=legend_text,
        showarrow=False,
        font=dict(size=11, color=THEME["text_secondary"], family="Funnel Display"),
        align="center",
    )






# --------------------------------------------------
# Shot Type mapping for filtering
# --------------------------------------------------
SHOT_TYPE_MAPPING = {
    'Alley-oop': 'alleyoop',
    'Driving Layup': 'drivinglayup',
    'Dunk': 'dunk',
    'Floater': 'floatingjumpshot',
    'Hook Shot': 'hookshot',
    'Jump Shot': ['jumpshot', 'pullupjumpshot', 'stepbackjumpshot', 'turnaroundjumpshot'],  # all jumpshot types
    'Layup': 'layup',
    'Tip-in': ['tipindunk', 'tipinlayup'],  # combined
    '2nd Chance': '2ndchance',
    'Off Turnover': 'fromturnover',
    'Paint': 'pointsinthepaint',
    'Fast Break': 'fastbreak',
    'Shot Blocked': 'blocked',
    'Pull-up jumper': 'pullup',
    'Turn-around jumper': 'turnaround',
    'Stepback jumper': 'stepback'
}

# Options for dropdown (sorted logically)
SHOT_TYPE_OPTIONS = [
    'Off Turnover',
    'Fast Break',
    '2nd Chance',
    'Paint',
    'Pull-up jumper',
    'Turn-around jumper',
    'Stepback jumper',
    'Floater',
    'Hook Shot',
    'Jump Shot',
    'Layup',
    'Tip-in',
    'Alley-oop',
    'Dunk',
    'Driving Layup', 
    'Shot Blocked'
]




# ---- Master config lookup ----
ZONE_CONFIG = {
    "small": {
        "shapes": ZONE_SHAPES_SMALL,
        "family": ZONE_FAMILY_SMALL,
        "label_fn": zone_label_xy,          # your existing function
        "three_to_mid": THREE_TO_MID_SMALL,
        "mid_to_three": MID_TO_THREE_SMALL,
    },
    "medium": {
        "shapes": ZONE_SHAPES_MEDIUM,
        "family": ZONE_FAMILY_MEDIUM,
        "label_fn": zone_label_xy_medium,
        "three_to_mid": THREE_TO_MID_MEDIUM,
        "mid_to_three": MID_TO_THREE_MEDIUM,
    },
    "large": {
        "shapes": ZONE_SHAPES_LARGE,
        "family": ZONE_FAMILY_LARGE,
        "label_fn": zone_label_xy_large,
        "three_to_mid": THREE_TO_MID_LARGE,
        "mid_to_three": MID_TO_THREE_LARGE,
    },
}



# --------------------------------------------------
# COURT DRAWING FUNCTION
# --------------------------------------------------
def create_half_court_layout(hoop_opacity=1.0):
    """
    Hoop-centered half court in FEET.

    x range: [-41.75, 5.25]  (midcourt to baseline, relative to hoop)
    y range: [-25, 25]
    """
    shapes = []

    # Paint (lane) - 12 ft wide; FT line is 15 ft from hoop => x = -15
    # Baseline relative is +5.25
    shapes.append(dict(
        type="rect",
        x0=-15.0, y0=-6.0, x1=5.25, y1=6.0,
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH)

    ))

    # Backboard: 6 ft wide, 4 ft in from the baseline (1.25 ft behind the hoop center).
    # hoop_opacity < 1 fades them (the zone chart uses this so its numbers stay readable).
    shapes.append(dict(
        type="line",
        x0=1.25, y0=-3.0, x1=1.25, y1=3.0,
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH),
        opacity=hoop_opacity,
    ))

    # Rim: 18 in diameter, centered on the hoop
    shapes.append(dict(
        type="circle",
        x0=-0.75, y0=-0.75, x1=0.75, y1=0.75,
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH),
        opacity=hoop_opacity,
    ))

    # Calculate the arc
    center_y = 15.0  # midpoint of your x0 and x1
    center_x = 0.0    # midpoint of your y0 and y1
    radius = 6.0

    # Create points for the top semi-circle
    theta = np.linspace(0, np.pi, 50)  # 0 to Ï€ for top half
    x_points = center_x + radius * np.cos(theta)
    y_points = center_y + radius * np.sin(theta)

    # Create the path
    path = f"M {x_points[0]},{y_points[0]}"
    for x, y in zip(x_points[1:], y_points[1:]):
        path += f" L {x},{y}"

    shapes.append(dict(
        type="path",
        path=path,
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH)
    ))

    # ---- 3PT LINE (NCAA, HOOP-CENTERED, CLIPPED TO HALF COURT) ----
    # ---- 3PT ARC AS LINE TRACE (RELIABLE) ----
    R_3PT = 22.15
    BASELINE_X = 5.25

    # angles that correspond to where the arc intersects the baseline
    theta_max = np.arccos(BASELINE_X / R_3PT)
    thetas = np.linspace(-theta_max, theta_max, 200)

    arc_x = R_3PT * np.cos(thetas)
    arc_y = R_3PT * np.sin(thetas)

    shapes.append(dict(
        type="line",  # dummy placeholder so layout still works
        x0=0, y0=0, x1=0, y1=0,
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH)

    ))

    rotated_shapes = [rotate_shape(s) for s in shapes]

    layout = go.Layout(
        shapes=rotated_shapes,
        xaxis=dict(
            range=[-32, 32],
            showgrid=False, zeroline=False, showticklabels=False
        ),
        yaxis=dict(
            range=[-3.5, R_MAX],
            showgrid=False, zeroline=False, showticklabels=False,
            scaleanchor="x", scaleratio=1
        ),
        plot_bgcolor=THEME["bg_chart"],
        paper_bgcolor=THEME["bg_chart"],
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=THEME["text_secondary"], size=14),
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=0.02,
            itemsizing="constant",
        ),
        margin=dict(l=4, r=4, t=8, b=4),
    )

    return layout


COURT_L_FT = 94.0
COURT_W_FT = 50.0
HALF_DIVIDER = 50.0        # in NCAA x-scale units (0..100)
HOOP_FROM_BASELINE_FT = 5.25
HOOP_X_FT = COURT_L_FT - HOOP_FROM_BASELINE_FT   # 88.75 ft from left baseline

def standardize_to_right_basket(dff, x_col="x", y_col="y"):
    out = dff.copy()
    x = out[x_col].astype(float).to_numpy()
    y = out[y_col].astype(float).to_numpy()

    x2 = x.copy()
    y2 = y.copy()


    # âœ… flip x
    left_half = x < 50
    x2[left_half] = 100.0 - x2[left_half].copy()

    # flip first half shots on other side of court, mirrored at FT nail line
    #first_half = (out['period']=='1st Half')
    #y2[first_half] = 100.0 - y2[first_half].copy()

    y2[left_half] = 100.0 - y2[left_half].copy()

    out2 = out.copy()

    out2["x_std"] = x2.copy()
    out2["y_std"] = y2.copy()


    return out2

def to_feet_hoop_centered(dff):
    """
    Convert standardized NCAA coords (0..100) -> feet, and then shift so:
      hoop is at (0, 0)
      x is distance from hoop toward midcourt (negative)
      baseline is at +5.25 ft
    """
    out = dff.copy()

    # NCAA scale: x in [0,100] maps to 94 ft length
    #            y in [0,100] maps to 50 ft width
    x_ft = out["x_std"] * (COURT_L_FT / 100.0)
    #y_ft = (out["y_std"] - 50.0) * (COURT_W_FT / 100.0)  # center at 0
    y_ft = (50.0 - out["y_std"]) * (COURT_W_FT / 100.0)

    # hoop-centered
    out["x_plot"] = x_ft - HOOP_X_FT
    out["y_plot"] = y_ft
    return out

def rotate_for_display(x, y):
    """
    Rotate coordinates so baseline is at the bottom.
    """
    return y, -x

def rotate_shape(shape):
    """
    Rotate a Plotly layout shape using the same rotation as the shots.
    """
    shape = shape.copy()

    if shape["type"] == "line":
        x0, y0 = rotate_for_display(shape["x0"], shape["y0"])
        x1, y1 = rotate_for_display(shape["x1"], shape["y1"])
        shape.update(x0=x0, y0=y0, x1=x1, y1=y1)

    elif shape["type"] in ("rect", "circle"):
        x0, y0 = rotate_for_display(shape["x0"], shape["y0"])
        x1, y1 = rotate_for_display(shape["x1"], shape["y1"])
        shape.update(x0=min(x0, x1), y0=min(y0, y1),
                     x1=max(x0, x1), y1=max(y0, y1))

    return shape

def load_team_data(team, gender="mbb", season=dl.CURRENT_SEASON):
    """Shot data for one team-season, in the format the charts expect (see data_loader.py)."""
    return dl.load_team_data(team, gender, season)


def polar_wedge(r0, r1, a0, a1, n=40):
    """
    Build a closed polygon (SVG path) for a radial wedge.
    Angles in degrees.
    """
    a_outer = np.linspace(np.radians(a0), np.radians(a1), n)
    a_inner = np.linspace(np.radians(a1), np.radians(a0), n)

    x = np.concatenate([
        r1 * np.cos(a_outer),
        r0 * np.cos(a_inner)
    ])
    y = np.concatenate([
        r1 * np.sin(a_outer),
        r0 * np.sin(a_inner)
    ])

    path = f"M {x[0]:.3f},{y[0]:.3f} "
    for xi, yi in zip(x[1:], y[1:]):
        path += f"L {xi:.3f},{yi:.3f} "
    path += "Z"
    return path






def shooting_summary(dff):
    if dff.empty:
        return {
            "fgm": 0,
            "fga": 0,
            "fg_pct": 0,
            "efg": 0,
            "pps": 0,
            "astd_pct": 0,
        }

    fga = dff["shot_id"].nunique()
    fgm = dff["made"].sum()

    threes = dff["is_three"]
    three_made = dff.loc[threes, "made"].sum()

    fg_pct = fgm / fga if fga else 0
    efg = (fgm + 0.5 * three_made) / fga if fga else 0
    pps = (fgm * 2 + three_made) / fga if fga else 0

    made = dff[dff["made"] == 1]
    astd_pct = made["assisted"].fillna(0).sum() / len(made) if len(made) else 0

    return {
        "fgm": fgm,
        "fga": fga,
        "fg_pct": fg_pct,
        "efg": efg,
        "pps": pps,
        "astd_pct": astd_pct,
    }


def team_title_with_logo(team, subtitle=None, logo_src=None):
    return html.Div(
        style={
            "display": "flex",
            "alignItems": "center",
            "justifyContent": "center",
            "gap": "12px",
        },
        children=[
            html.Img(
                src=logo_src,
                style={
                    "height": "80px",
                    "width": "64px",
                    "objectFit": "contain"
                }
            ),
            html.Div(
                [
                    html.Div(
                        team,
                        style={
                            "fontSize": "28px",
                            "fontWeight": 700,
                            "color": THEME["text_primary"]
                        }
                    ),
                    subtitle and html.Div(
                        subtitle,
                        style={
                            "fontSize": "16px",
                            "color": THEME["text_secondary"]
                        }
                    )
                ]
            )
        ]
    )


def chart_title(team, side, logo):
    return (
        f"<span style='display:flex;align-items:center;gap:8px;'>"
        f"<img src='{logo}' style='height:30px;'>"
        f"<span>{team} <u>{side}</u></span>"
        f"</span>"
    )

def chart_header(team, side, logo, season=None):
    """Logo + "Offense"/"Defense"; past seasons get a short year first, e.g. "22-23 Offense"."""
    if season is not None and season != dl.CURRENT_SEASON:
        side = f"{str(season - 1)[2:]}-{str(season)[2:]} {side}"
    return html.Div(
        style={
            "display": "flex",
            "alignItems": "center",
            "justifyContent": "center",
            "gap": "8px",
            "fontFamily": "Funnel Display",
            "fontWeight": 600,
            "fontSize": "18px",
            "color":THEME['text_primary']
        },
        children=[
            html.Img(src=logo, style={"height": "30px"}),
            html.Span(f"{side}")
        ]
    )


def stat_card(label, value, subvalue=None, sublabel=None):
    return html.Div(
        [
            html.Div(
                label,
                style={
                    "fontSize": "11px",
                    "color": THEME["text_secondary"],
                    "textTransform": "uppercase",
                    "letterSpacing": "0.04em",
                }
            ),
            sublabel is not None and html.Div(
                sublabel or "\u00a0",   # blank line keeps cards the same height
                style={
                    "fontSize": "11px",
                    "color": THEME["text_muted"],
                }
            ),
            html.Div(
                value,
                style={
                    "fontSize": "17px",
                    "fontWeight": 600,
                    "color": THEME["text_primary"],
                }
            ),
            subvalue and html.Div(
                subvalue,
                style={
                    "fontSize": "11px",
                    "color": THEME["text_muted"],
                    "marginTop": "6px",
                }
            ),
        ],
        style={
            "background": THEME["bg_card"],
            "borderRadius": "10px",
            "padding": "10px 12px",
            "boxShadow": THEME["shadow_sm"],
            "textAlign": "center",
        }
    )



def stat_row(cards):
    return dbc.Row(
        [dbc.Col(card, xs=3) for card in cards],
        className="g-2 mb-2"
    )


def shot_breakdown_stats(dff):
    total = len(dff)

    def pct(mask):
        att = mask.sum()
        made = dff.loc[mask, "made"].sum()
        return f"{made/att:.1%}" if att else "-"

    dff = dff.copy()
    dff["dist"] = np.sqrt(dff["x_plot"]**2 + dff["y_plot"]**2)
    dff["angle"] = np.degrees(np.arctan2(dff["y_plot"], -dff["x_plot"]))
    dff["zone"] = dff.apply(assign_zone, axis=1).astype(str)
    # reconcile ONCE
    if "shot_range" in dff.columns:
        dff = reconcile_zone_with_shot_range(dff)


    debug = dff.assign(
        zone_three = dff["zone"].str.contains("3"),
        range_three = dff["is_three"]
    )

    #print(dff["zone"].value_counts())

    # Rim / Close = rim + non-rim paint
    rim_close = dff["zone"].isin(["Rim"])

    # Midrange ring
    #mid_long = dff["zone"].str.contains("Mid")
    mid_long = dff["zone"].str.contains(r"\bMid\b")

    # Midrange ring
    mid_short = dff["zone"].str.contains("Paint")

    # Threes
    three = dff["is_three"]

    left = dff["angle"] < -22
    middle = dff["angle"].between(-22, 22)
    right = dff["angle"] > 22

    rim_f = rim_close.mean() * 100 if total else 0
    mid_long_f = mid_long.mean() * 100 if total else 0
    mid_short_f = mid_short.mean() * 100 if total else 0
    three_f = three.mean() * 100 if total else 0

    left_f = left.mean() * 100 if total else 0
    midline_f = middle.mean() * 100 if total else 0
    right_f = right.mean() * 100 if total else 0

    def ast_pct(mask):
        made = dff.loc[mask & (dff["made"] == 1)]
        if len(made) == 0:
            return "-"
        assisted = made["assisted"].fillna(0).sum()
        return f"{assisted / len(made):.0%}"


    return {
        "fg": [
            ("Rim FG%", pct(rim_close)),
            ("S-Mid FG%", pct(mid_short)),
            ("L-Mid FG%", pct(mid_long)),
            ("3P FG%", pct(three)),
        ],
        "ast": [
            ("Close Ast%", ast_pct(rim_close)),
            ("S-Mid Ast%", ast_pct(mid_short)),
            ("L-Mid Ast%", ast_pct(mid_long)),
            ("3P Ast%", ast_pct(three)),
        ],
        "freq_vals": (rim_f, mid_short_f, mid_long_f, three_f),
        # distance ranges shown under the FG% labels (same cutoffs as the zones)
        "ranges": [
            f"0–{R_RIM:g} ft",
            f"{R_RIM:g}–{R_PAINT_EDGE:g} ft",
            f"{R_PAINT_EDGE:g}+ ft",
            "",
        ],
}


def freq_bar(labels, values, colors=None):
    if colors is None:
        colors = THEME["freq_colors"]

    return html.Div(
        [
            # --- stacked bar ---
            html.Div(
                [
                    html.Div(
                        style={
                            "width": f"{v:.1f}%",
                            "backgroundColor": c,
                            "height": "100%",
                        }
                    )
                    for v, c in zip(values, colors)
                ],
                style={
                    "display": "flex",
                    "height": "12px",
                    "borderRadius": "6px",
                    "overflow": "hidden",
                    "background": THEME["freq_bg"]
                }
            ),

            # --- legend with colored dots ---
            html.Div(
                [
                    html.Span(
                        "% of shots:",
                        style={"fontWeight": 600, "marginRight": "1px"}
                    ),

                    *[
                        html.Span(
                            [
                                # colored dot
                                html.Span(
                                    "●",
                                    style={
                                        "color": c,
                                        "fontSize": "11px",
                                        "marginRight": "1px",
                                        "lineHeight": "1"
                                    }
                                ),
                                f"{l}: {v:.0f}%"
                            ],
                            style={
                                "margin": "0 3px",
                                "whiteSpace": "nowrap"
                            }
                        )
                        for l, v, c in zip(labels, values, colors)
                    ]
                ],
                style={
                    "fontSize": "12px",
                    "color": THEME["text_secondary"],
                    "marginTop": "10px",
                    "marginLeft": "5px",
                    "display": "flex",
                    "justifyContent": "left",
                    "flexWrap": "wrap",
                    "alignItems": "left"
                }
            )
        ],
        style={
            "background": THEME["bg_card"],
            "boxShadow": THEME["shadow_sm"],
            "borderRadius": "10px",
            "padding": "3px 4px"
        }
    )


def empty_shot_figure(message="No shots match the selected filters"):
    fig = go.Figure(layout=create_half_court_layout())

    fig.add_annotation(
        text=message,
        x=0.5, y=0.8,
        xref="paper", yref="paper",
        showarrow=False,
        font=dict(
            size=16,
            color=THEME["text_secondary"],
            family="Funnel Display"
        ),
        align="center"
    )

    fig.update_layout(
        plot_bgcolor=THEME["bg_chart"],
        paper_bgcolor=THEME["bg_chart"]
    )


    return fig


def formatNames(ncaa, col='team_name'):

    ncaa[col] = ncaa[col].str.replace(' St.$', ' State', regex=True)
    ncaa[col] = ncaa[col].str.replace(r'Mississippi Val.', 'Mississippi Valley State')
    ncaa[col] = ncaa[col].str.replace("Miami (FL)", "Miami FL")
    ncaa[col] = ncaa[col].str.replace("LIU", "Long Island")
    ncaa[col] = ncaa[col].str.replace("UNI", "Northern Iowa")
    ncaa[col] = ncaa[col].str.replace("Ark.-Pine Bluff", "Arkansas Pine Bluff")
    ncaa[col] = ncaa[col].str.replace("Ky.", "Kentucky", regex=True)
    ncaa[col] = ncaa[col].str.replace("VMI", "Virginia Military", regex=True)
    ncaa[col] = ncaa[col].str.replace("Saint Mary's (CA)", "Saint Mary's", regex=False)
    ncaa[col] = ncaa[col].str.replace("UIW", "Incarnate Word", regex=True)
    ncaa[col] = ncaa[col].str.replace("Ga.", "Georgia", regex=True)
    ncaa[col] = ncaa[col].str.replace("Fla.", "Florida", regex=True)
    #ncaa[col] = ncaa[col].str.replace("St. John's (NY)", "St. John's", regex=False)
    ncaa[col] = ncaa[col].str.replace("UTRGV", "UT Rio Grande Valley", regex=True)
    ncaa[col] = ncaa[col].str.replace("Purdue Fort Wayne", "Purdue FW", regex=True)
    ncaa[col] = ncaa[col].str.replace("Ind.", "Indiana", regex=False)
    ncaa[col] = ncaa[col].str.replace("Mo.", "Missouri", regex=False)
    ncaa[col] = ncaa[col].str.replace("Ala.", "Alabama", regex=False)
    ncaa[col] = ncaa[col].str.replace("FGCU", "Florida Gulf Coast", regex=False)
    ncaa[col] = ncaa[col].str.replace("FDU", "Fairleigh Dickinson", regex=False)
    ncaa[col] = ncaa[col].str.replace("Mich.", "Michigan", regex=False)
    ncaa[col] = ncaa[col].str.replace("Miss.", "Mississippi", regex=False)
    ncaa[col] = ncaa[col].str.replace("Ill.", "Illinois", regex=False)
    ncaa[col] = ncaa[col].str.replace("Caro.", "Carolina", regex=False)
    ncaa[col] = ncaa[col].str.replace("Tenn.", "Tennessee", regex=False)
    ncaa[col] = ncaa[col].str.replace("Ark.", "Arkansas", regex=False)
    ncaa[col] = ncaa[col].str.replace("Colo.", "Colorado", regex=False)
    ncaa[col] = ncaa[col].str.replace("So.", "Southern", regex=False)
    ncaa[col] = ncaa[col].str.replace("La.", "Louisiana", regex=False)
    ncaa[col] = ncaa[col].str.replace("Ariz.", "Arizona", regex=False)
    ncaa[col] = ncaa[col].str.replace("Wash.", "Washington", regex=False)
    ncaa[col] = ncaa[col].str.replace("Conn.", "Connecticut", regex=False)
    ncaa[col] = ncaa[col].str.replace("Southern California", "USC", regex=False)
    ncaa[col] = ncaa[col].str.replace("Bethune-Cookman", "Bethune Cookman", regex=False)
    ncaa[col] = ncaa[col].str.replace("Alcorn", "Alcorn State", regex=False)
    ncaa[col] = ncaa[col].str.replace("Gardner-Webb", "Gardner Webb", regex=False)
    ncaa[col] = ncaa[col].str.replace("A&M-Corpus Christi", "Texas A&M CC", regex=False)
    ncaa[col] = ncaa[col].str.replace("SFA", "Stephen F Austin", regex=False)
    ncaa[col] = ncaa[col].str.replace("UT Martin", "Tennessee Martin", regex=False)
    ncaa[col] = ncaa[col].str.replace("SFA", "Stephen F Austin", regex=False)
    ncaa[col] = ncaa[col].str.replace("UT Martin", "Tennessee Martin", regex=False)
    ncaa[col] = ncaa[col].str.replace("Middle Tennessee", "Middle Tennessee State", regex=False)
    ncaa[col] = ncaa[col].str.replace("UNCW", "UNC Wilmington", regex=False)
    ncaa[col] = ncaa[col].str.replace("Grambling", "Grambling State", regex=False)
    ncaa[col] = ncaa[col].str.replace("Lamar University", "Lamar", regex=False)
    ncaa[col] = ncaa[col].str.replace("Miami (OH)", "Miami OH", regex=False)
    ncaa[col] = ncaa[col].str.replace("California Baptist", "Cal Baptist", regex=False)
    ncaa[col] = ncaa[col].str.replace("LMU (CA)", "Loyola Marymount", regex=False)
    ncaa[col] = ncaa[col].str.replace("Sam Houston", "Sam Houston State", regex=False)
    ncaa[col] = ncaa[col].str.replace("FIU", "Florida International", regex=False)
    ncaa[col] = ncaa[col].str.replace("NIU", "Northern Illinois", regex=False)
    ncaa[col] = ncaa[col].str.replace("Mount St. Mary's", "Mount Saint Mary's", regex=False)
    ncaa[col] = ncaa[col].str.replace("CSU Bakersfield", "Cal State Bakersfield", regex=False)
    ncaa[col] = ncaa[col].str.replace("N.C. A&T", "North Carolina A&T", regex=False)
    ncaa[col] = ncaa[col].str.replace("St. Thomas (MN)", "St. Thomas", regex=False)
    ncaa[col] = ncaa[col].str.replace("East Texas A&M", "Texas A&M Commerce", regex=False)
    ncaa[col] = ncaa[col].str.replace("Boston U.", "Boston U", regex=False)
    ncaa[col] = ncaa[col].str.replace("Prairie View", "Prairie View A&M", regex=False)
    ncaa[col] = ncaa[col].str.replace("Loyola Maryland", "Loyola MD", regex=False)
    ncaa[col] = ncaa[col].str.replace("Cal St. Fullerton", "Cal State Fullerton", regex=False)
    ncaa[col] = ncaa[col].str.replace("Army West Point", "Army", regex=False)
    ncaa[col] = ncaa[col].str.replace("UTSA", "UT San Antonio", regex=False)
    ncaa[col] = ncaa[col].str.replace("App State", "Appalachian State", regex=False)
    ncaa[col] = ncaa[col].str.replace("ETSU", "East Tennessee State", regex=False)
    ncaa[col] = ncaa[col].str.replace("Southern Mississippi", "Southern Miss", regex=False)
    ncaa[col] = ncaa[col].str.replace("UIC", "Illinois Chicago", regex=False)
    ncaa[col] = ncaa[col].str.replace("Massachusetts", "UMass", regex=False)
    ncaa[col] = ncaa[col].str.replace("Seattle U", "Seattle", regex=False)
    ncaa[col] = ncaa[col].str.replace("Southern U.", "Southern", regex=False)
    ncaa[col] = ncaa[col].str.replace("N.C. Central", "North Carolina Central", regex=False)
    ncaa[col] = ncaa[col].str.replace("Southeast Missouri State", "Southeast Missouri", regex=False)
    ncaa[col] = ncaa[col].str.replace("UMES", "Maryland Eastern Shore", regex=False)
    ncaa[col] = ncaa[col].str.replace("Purdue FW", "Purdue Fort Wayne", regex=False)
    ncaa[col] = ncaa[col].str.replace("ULM", "Louisiana Monroe", regex=False)
    ncaa[col] = ncaa[col].str.replace("Queens (NC)", "Queens", regex=False)
    ncaa[col] = ncaa[col].str.replace("UAlbany", "Albany", regex=False)
    ncaa[col] = ncaa[col].str.replace("Col. of Charleston", "Charleston", regex=False)
    ncaa[col] = ncaa[col].str.replace("Georgiadner-Webb", "Gardner Webb", regex=False)
    ncaa[col] = ncaa[col].str.replace("Western Georgia", "West Georgia", regex=False)

    return ncaa

# --------------------------------------------------
# SHOT CHART FUNCTION
# --------------------------------------------------
def make_shot_chart(dff, title):
    fig = go.Figure(layout=create_half_court_layout())

    ax, ay = rotate_for_display(ARC_X, ARC_Y)

    fig.add_trace(go.Scatter(
        x=ax,
        y=ay,
        mode="lines",
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH),
        hoverinfo="skip",
        showlegend=False
    ))


    # Bottom corner (left/right)
    cx1, cy1 = rotate_for_display(
        np.array([-BASELINE_X, BASELINE_X]),
        np.array([-ARC_Y.max(), -ARC_Y.max()])
    )

    cx2, cy2 = rotate_for_display(
        np.array([-BASELINE_X, BASELINE_X]),
        np.array([ARC_Y.max(), ARC_Y.max()])
    )

    fig.add_trace(go.Scatter(
        x=cx1, y=cy1,
        mode="lines",
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH),
        hoverinfo="skip",
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=cx2, y=cy2,
        mode="lines",
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH),
        hoverinfo="skip",
        showlegend=False
    ))

    made = dff[dff["made"] == 1]
    miss = dff[dff["made"] == 0]

    # Rotate shot coordinates
    mx, my = rotate_for_display(miss["x_plot"], miss["y_plot"])
    gx, gy = rotate_for_display(made["x_plot"], made["y_plot"])

    fig.add_trace(go.Scattergl(
        x=gx, y=gy,
        mode="markers",
        marker=dict(size=7, color=THEME["make"]),
        name="Make",
        hoverinfo="skip"
    ))
    
    fig.add_trace(go.Scattergl(
        x=mx, y=my,
        mode="markers",
        marker=dict(size=7, color=THEME["miss"]),
        name="Miss",
        hoverinfo="skip"
    ))

    fig.update_layout(
        plot_bgcolor=THEME["bg_chart"],
        paper_bgcolor=THEME["bg_chart"]
    )



    # ---- add summary stats on shots view too ----
    dff2 = dff.copy()
    dff2.loc[:, "dist"]  = np.sqrt(dff2["x_plot"]**2 + dff2["y_plot"]**2)
    dff2.loc[:, "angle"] = np.degrees(np.arctan2(dff2["y_plot"], -dff2["x_plot"]))
    dff2.loc[:, "zone"]  = dff2.apply(assign_zone, axis=1)

    # reconcile ONCE
    if "shot_range" in dff2.columns:
        dff2 = reconcile_zone_with_shot_range(dff2)

    #print(shooting_summary(dff2))

    # fg_line, pps_line, astd_line = shooting_summary(dff2)
    # add_chart_subtitle(fig, fg_line, pps_line, astd_line)

    summary = shooting_summary(dff2)

    fg_line  = f"{summary['fg_pct']:.1%} FG · {summary['fgm']}/{summary['fga']}"
    pps_line = f"{summary['efg']:.1%} eFG · {summary['pps']:.3f} pts/shot"
    
    add_chart_subtitle(
        fig,
        fg_line,
        pps_line,
        f"{summary['astd_pct']:.1%} Ast'd"
    )
    add_signature(fig)



    return fig

def make_zone_chart(dff, title, zone_size="small", pct_ranges=None):
 
    fig = go.Figure(layout=create_half_court_layout(hoop_opacity=HOOP_OPACITY))

    
 
    config = ZONE_CONFIG[zone_size]
    zone_shapes = config["shapes"]
    zone_family_map = config["family"]
    label_fn = config["label_fn"]
 
    dff.loc[:, "dist"] = np.sqrt(dff["x_plot"]**2 + dff["y_plot"]**2)
    dff.loc[:, "angle"] = np.degrees(np.arctan2(dff["y_plot"], -dff["x_plot"]))
    dff.loc[:, "zone"] = dff.apply(
        lambda row: assign_zone_sized(row, zone_size), axis=1
    )
 
    if "shot_range" in dff.columns:
        dff = reconcile_zone_sized(dff, zone_size)
 
    zs = (
        dff.groupby("zone")
        .agg(att=("made", "count"), made=("made", "sum"))
        .reset_index()
    )
    zs["pct"] = zs["made"] / zs["att"]
 
    all_zones = pd.DataFrame({"zone": list(zone_shapes.keys())})
    zs = all_zones.merge(zs, on="zone", how="left")
    zs["att"] = zs["att"].fillna(0).astype(int)
    zs["made"] = zs["made"].fillna(0).astype(int)
    zs["pct"] = zs["pct"].fillna(0)
 
    for _, r in zs.iterrows():
        shape = zone_shapes[r["zone"]].copy()
        shape["line"] = {"width": 4, "color": THEME["bg_chart"]}
 
        fig.add_shape(
            **shape,
            fillcolor=zone_color(r["pct"], r["zone"], zone_family_map, pct_ranges),
            opacity=0.75,
            layer="below",
        )
 
        x_txt, y_txt = label_fn(r["zone"])
 
        if r.att == 0:
            text_display = (
                "<span style='line-height: 1.0; font-size: 10px'>None</span>"
            )
        else:
            text_display = (
                f"<span style='line-height: 1.0'>"
                f"{int(r.made)}/{int(r.att)}<br>"
                f"<span style='font-size: 13px'>{r.pct:.0%}</span></span>"
            )
 
        fig.add_trace(go.Scatter(
            x=[x_txt], y=[y_txt],
            text=[text_display],
            mode="text",
            textfont=dict(
                size=14,
                family="Funnel Display, sans-serif",
                color=THEME["bg_chart"],
                weight=600,
            ),
            showlegend=False,
            hoverinfo="skip",
        ))
 
    fig.update_layout(
        plot_bgcolor=THEME["bg_chart"],
        paper_bgcolor=THEME["bg_chart"],
        showlegend=False,
    )
 
    summary = shooting_summary(dff)
    fg_line = f"{summary['fg_pct']:.1%} FG · {summary['fgm']}/{summary['fga']}"
    pps_line = f"{summary['efg']:.1%} eFG · {summary['pps']:.3f} pts/shot"
    add_chart_subtitle(fig, fg_line, pps_line, f"{summary['astd_pct']:.0%} Ast'd")
    add_signature(fig)
 
    return fig





def create_hexagon_path(cx, cy, size):
    """
    Create SVG path for a hexagon centered at (cx, cy) with given size.
    Returns path string for Plotly shape.
    Note: cx, cy should already be rotated for display.
    """
    # Flat-top hexagon (horizontal orientation in rotated display space)
    angles = np.linspace(0, 2*np.pi, 7)
    x_points = cx + size * np.cos(angles)
    y_points = cy + size * np.sin(angles)
    
    path = f"M {x_points[0]:.3f},{y_points[0]:.3f}"
    for x, y in zip(x_points[1:], y_points[1:]):
        path += f" L {x:.3f},{y:.3f}"
    path += " Z"
    return path

def generate_hexagonal_grid(x_min, x_max, y_min, y_max, hex_size):
    """
    Generate centers for a hexagonal grid covering the court area.
    Returns list of (x, y) tuples for hex centers.
    """
    hex_height = hex_size * np.sqrt(3)
    hex_width = hex_size * 2
    
    centers = []
    
    # Vertical spacing between rows
    row_spacing = hex_height
    # Horizontal spacing between columns
    col_spacing = hex_width * 0.75
    
    row = 0
    y = y_min
    while y <= y_max + hex_height:
        x_offset = (col_spacing / 2) if (row % 2 == 1) else 0
        x = x_min + x_offset
        
        while x <= x_max + hex_width:
            centers.append((x, y))
            x += col_spacing
        
        y += row_spacing
        row += 1
    
    return centers

def assign_shots_to_hexagons(dff, hex_centers, base_hex_size):
    """
    Assign shots to hexagons and calculate stats for each hex.
    Returns DataFrame with hex stats.
    """
    hex_data = []
    
    for cx, cy in hex_centers:
        # Find shots within this hexagon (using circular approximation)
        distances = np.sqrt((dff['x_plot'] - cx)**2 + (dff['y_plot'] - cy)**2)
        hex_shots = dff[distances <= base_hex_size]
        
        if len(hex_shots) > 0:
            made = hex_shots['made'].sum()
            total = len(hex_shots)
            fg_pct = made / total if total > 0 else 0
            
            hex_data.append({
                'cx': cx,
                'cy': cy,
                'made': made,
                'attempts': total,
                'fg_pct': fg_pct,
            })
    
    return pd.DataFrame(hex_data)

def calculate_hex_size_and_color(row, base_size, min_shots=3, max_shots=50):
    """
    Calculate hexagon size based on shot volume and color based on FG%.
    """
    attempts = row['attempts']
    fg_pct = row['fg_pct']
    
    # Scale hexagon size based on shot volume (between 0.4x and 1.5x base size)
    size_scale = 0.4 + (min(attempts, max_shots) / max_shots) * 1.1
    hex_size = base_size * size_scale
    
    # Color based on FG% (using same peach colorscale as zones)
    # Normalize FG% to 0-1 range (roughly 25% to 65% shooting)
    color_t = np.clip((fg_pct - 0.25) / 0.40, 0, 1)
    color = sample_colorscale("Portland", color_t)[0]
    
    return hex_size, color

def make_hexagon_chart(dff, title, avg_bands=None):
    """
    BBall-Index-style hexbin shot chart.
    - Hex grid covers the half court
    - SIZE ∝ shot volume in that bin
    - COLOR = blue (below NCAA avg) → white → red (above NCAA avg)
    """
    dff = dff.copy()
    dff.loc[:, "dist"]  = np.sqrt(dff["x_plot"]**2 + dff["y_plot"]**2)
    dff.loc[:, "angle"] = np.degrees(np.arctan2(dff["y_plot"], -dff["x_plot"]))
    dff.loc[:, "zone"]  = dff.apply(assign_zone, axis=1)
    if "shot_range" in dff.columns:
        dff = reconcile_zone_with_shot_range(dff)

    fig = go.Figure(layout=create_half_court_layout())

    # ---- Hex grid parameters ----
    HEX_SIZE = 2.25          # max circumradius in feet (each hex covers ~13 sq ft)
    # Min attempts to render a hex, scaled to the sample: full teams need more,
    # single players or short date ranges need fewer or the chart goes empty.
    n_shots = len(dff)
    MIN_SHOTS = 2 if n_shots < 300 else 3 if n_shots < 800 else 4

    hex_centers = make_hex_grid(hex_size=HEX_SIZE)

    hex_df = bin_shots_to_hex(
        shot_x=dff["x_plot"].values,
        shot_y=dff["y_plot"].values,
        shot_made=dff["made"].values,
        hex_centers=hex_centers,
        hex_size=HEX_SIZE,
    )

    if hex_df.empty:
        return empty_shot_figure("Not enough shots for hex chart")

    hex_df = hex_df[hex_df["attempts"] >= MIN_SHOTS].copy()

    # ---- Size scaling ----
    max_att = max(hex_df["attempts"].quantile(0.875), 1)
    hex_df["size_frac"] = (hex_df["attempts"] / max_att).clip(0, 1)
    hex_df["draw_size"] = HEX_SIZE * (0.3 + 0.70 * hex_df["size_frac"])

    # ---- Color: FG% vs NCAA average at that distance ----
    hex_df["ncaa_avg"] = hex_df["avg_dist"].apply(lambda d: ncaa_expected_fg(d, avg_bands))
    hex_df["fg_diff"]  = hex_df["fg_pct"] - hex_df["ncaa_avg"]
    hex_df["color"]    = hex_df["fg_diff"].apply(
        lambda d: hex_color_from_diff(d, max_diff=0.2)
    )

    # ---- Draw hexagons ----
    for _, row in hex_df.iterrows():
        rx, ry = rotate_for_display(row["cx"], row["cy"])
        path = hexagon_path(rx, ry, row["draw_size"])
        fig.add_shape(
            type="path",
            path=path,
            fillcolor=row["color"],
            line=dict(color=THEME["bg_chart"], width=1.25),
            opacity=1.0,
            layer="below",
        )

    # ---- Court lines ON TOP ----
    ax, ay = rotate_for_display(ARC_X, ARC_Y)
    fig.add_trace(go.Scatter(
        x=ax, y=ay, mode="lines",
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH),
        hoverinfo="skip", showlegend=False,
    ))

    cx1, cy1 = rotate_for_display(
        np.array([-BASELINE_X, BASELINE_X]),
        np.array([-ARC_Y.max(), -ARC_Y.max()]),
    )
    cx2, cy2 = rotate_for_display(
        np.array([-BASELINE_X, BASELINE_X]),
        np.array([ARC_Y.max(), ARC_Y.max()]),
    )
    for cx_line, cy_line in [(cx1, cy1), (cx2, cy2)]:
        fig.add_trace(go.Scatter(
            x=cx_line, y=cy_line, mode="lines",
            line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH),
            hoverinfo="skip", showlegend=False,
        ))

    # ---- Finish ----
    fig.update_layout(
        plot_bgcolor=THEME["bg_chart"],
        paper_bgcolor=THEME["bg_chart"],
        showlegend=False,
    )

    add_hex_legend(fig, THEME)

    summary = shooting_summary(dff)
    fg_line  = f"{summary['fg_pct']:.1%} FG · {summary['fgm']}/{summary['fga']}"
    pps_line = f"{summary['efg']:.1%} eFG · {summary['pps']:.3f} pts/shot"
    add_chart_subtitle(fig, fg_line, pps_line, f"{summary['astd_pct']:.1%} Ast'd")
    add_signature(fig)

    return fig

def make_heatmap_chart(dff, title):
    """
    Continuous KDE-style heatmap of shot density.
    """

    dff = dff.copy()
    dff.loc[:, "dist"]  = np.sqrt(dff["x_plot"]**2 + dff["y_plot"]**2)
    dff.loc[:, "angle"] = np.degrees(np.arctan2(dff["y_plot"], -dff["x_plot"]))
    dff.loc[:, "zone"]  = dff.apply(assign_zone, axis=1)
    if "shot_range" in dff.columns:
        dff = reconcile_zone_with_shot_range(dff)

    from scipy.ndimage import gaussian_filter

    fig = go.Figure(layout=create_half_court_layout())

    # Rotate shot coordinates for display
    all_x, all_y = rotate_for_display(dff["x_plot"].values, dff["y_plot"].values)

    # get two dataframes of just 3P makes and 2P makes
    dff_made = dff.loc[(dff['result']=='made')]
    dff_three = dff.loc[dff['is_three'] & (dff['result']=='made')]
    dff_two = dff.loc[(dff['zone'].str.contains('Mid')) & (dff['result']=='made')]

    # create new numpy arrays for these makes
    all_x2, all_y2 = rotate_for_display(dff_two["x_plot"].values, dff_two["y_plot"].values)
    all_x3, all_y3 = rotate_for_display(dff_three["x_plot"].values, dff_three["y_plot"].values)
    made_x, made_y = rotate_for_display(dff_made["x_plot"].values, dff_made["y_plot"].values)

    # get all makes
    all_x = np.concatenate([made_x, all_x3])
    all_y = np.concatenate([made_y, all_y3])

    # all_x = np.concatenate([made_x, all_x2, all_x3, all_x3])
    # all_y = np.concatenate([made_y, all_y2, all_y3, all_y3])

    #print(dff['is_three'])

    #print('all_x')
    #print(all_x)

    # --------------------------------------------------
    # Build a fine grid and bin shots into it
    # --------------------------------------------------
    nx, ny = 80, 80  # grid resolution (higher = smoother but slower)

    x_min, x_max = -30, 30
    y_min, y_max = -6, 38


    x_bins = np.linspace(x_min, x_max, nx + 1)
    y_bins = np.linspace(y_min, y_max, ny + 1)

    # 2D histogram (raw counts)
    H, _, _ = np.histogram2d(all_x, all_y, bins=[x_bins, y_bins])

    #print("H")
    #print(H.shape)
    #print(H)

    # --------------------------------------------------
    # Normalize to % of total shots before smoothing
    # --------------------------------------------------
    total_shots = H.sum()
    H_pct = (H / total_shots) * 100 if total_shots > 0 else H
    #print("H_pct")
    #print(H_pct.shape)
    #print(H_pct)

    # --------------------------------------------------
    # Gaussian smooth â†’ continuous density surface
    # --------------------------------------------------
    sigma = 2.5
    H_smooth = gaussian_filter(H_pct, sigma=sigma)

    # Log-transform to prevent rim from drowning everything
    H_log = np.log1p(H_smooth * 50)

    # Mask: only show areas where the smoothed density
    # corresponds to roughly 5+ shots clustering together.
    # 5 shots / total_shots * 100 gives us our raw % threshold,
    # then we run it through the same log transform to match.
    min_shots = 3
    min_pct = (min_shots / total_shots) * 100 if total_shots > 0 else 0
    min_threshold = np.log1p(min_pct * 0.3)  # ~0.3 accounts for gaussian spreading the density out

    H_masked = np.where(H_log < min_threshold, np.nan, H_log)
    #print("H_masked")
    #print(H_masked.shape)
    #print(H_masked)

    #print('-----------------\n')

    # Grid centers for plotting
    x_centers = (x_bins[:-1] + x_bins[1:]) / 2
    y_centers = (y_bins[:-1] + y_bins[1:]) / 2

    # --------------------------------------------------
    # Colorscale: transparent cool â†’ opaque hot
    # --------------------------------------------------
    colorscale = [
        [0.0,  "rgba(30,  60, 180, 0.0)"],   # fully transparent
        [0.1, "rgba(40,  90, 200, 0.8)"],   # faint blue
        [0.3,  "rgba(60, 160, 220, 0.85)"],   # light blue
        [0.4,  "rgba(180, 220,  80, 0.9)"],   # yellow-green
        [0.5,  "rgba(240, 180,  40, 0.7)"],  # orange
        [0.65, "rgba(230,  80,  40, 0.7)"],  # red-orange
        [1.0,  "rgba(180,  20,  20, 0.7)"],  # deep red
    ]

    # --------------------------------------------------
    # Expanded colorscale with more granular thresholds
    # Deep red reserved for elite shooting (60%+)
    # --------------------------------------------------
    # colorscale = [
    #     [0.0,  "rgba(50,  30, 120, 0.0)"],    # deep purple (terrible, <25% FG)
    #     [0.15, "rgba(60,  60, 160, 0.25)"],   # dark purple
    #     [0.25, "rgba(70,  90, 200, 0.5)"],    # dark blue (~30-35% FG)
    #     [0.35, "rgba(90, 130, 230, 0.5)"],   # medium blue (~35-40% FG)
    #     [0.45, "rgba(120, 170, 240, 0.5)"],  # light blue (~40-45% FG)
    #     [0.65,  "rgba(160, 200, 220, 0.5)"],   # very light blue (~47-50% FG - neutral)
    #     [0.75, "rgba(200, 220, 140, 0.5)"],   # yellow-green (~50-53% FG)
    #     [0.8,  "rgba(240, 200,  80, 0.6)"],   # yellow (~53-56% FG)
    #     [0.85, "rgba(255, 170,  60, 0.7)"],   # light orange (~56-59% FG)
    #     [0.9, "rgba(250, 120,  50, 0.8)"],   # orange (~59-65% FG)
    #     [0.95, "rgba(230,  70,  40, 0.85)"],  # red-orange (~65-70% FG)
    #     [1.0,  "rgba(200,  30,  30, 0.9)"],   # deep red (elite 70%+ FG)
    # ]

    fig.add_trace(go.Heatmap(
        x=x_centers,
        y=y_centers,
        z=H_masked.T,           # transpose: plotly expects z[y][x]
        colorscale=colorscale,
        showscale=False,
        connectgaps=True,       # interpolate across NaN gaps for smoothness
        zsmooth='best',         # bilinear smoothing on render
        opacity=0.85,
        hoverinfo='skip',
    ))

    # --------------------------------------------------
    # Court lines drawn ON TOP of heatmap
    # --------------------------------------------------
    # 3PT arc
    ax, ay = rotate_for_display(ARC_X, ARC_Y)
    fig.add_trace(go.Scatter(
        x=ax, y=ay,
        mode="lines",
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH),
        hoverinfo="skip",
        showlegend=False
    ))

    # Corner 3PT lines
    cx1, cy1 = rotate_for_display(
        np.array([-BASELINE_X, BASELINE_X]),
        np.array([-ARC_Y.max(), -ARC_Y.max()])
    )
    cx2, cy2 = rotate_for_display(
        np.array([-BASELINE_X, BASELINE_X]),
        np.array([ARC_Y.max(), ARC_Y.max()])
    )
    fig.add_trace(go.Scatter(
        x=cx1, y=cy1, mode="lines",
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH),
        hoverinfo="skip", showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=cx2, y=cy2, mode="lines",
        line=dict(color=COURT_LINE_COLOR, width=COURT_LINE_WIDTH),
        hoverinfo="skip", showlegend=False
    ))

    fig.update_layout(
        plot_bgcolor=THEME["bg_chart"],
        paper_bgcolor=THEME["bg_chart"],
        showlegend=False
    )

    # --------------------------------------------------
    # Summary stats
    # --------------------------------------------------
    summary = shooting_summary(dff)
    fg_line  = f"{summary['fg_pct']:.1%} FG · {summary['fgm']}/{summary['fga']}"
    pps_line = f"{summary['efg']:.1%} eFG · {summary['pps']:.3f} pts/shot"
    add_chart_subtitle(fig, fg_line, pps_line, f"{summary['astd_pct']:.1%} Ast'd")
    add_signature(fig)

    return fig



def assign_zone(row):
    d = row["dist"]      # distance from hoop (ft)
    a = row["angle"]     # angle in degrees
                          # (+ = RIGHT side after rotation)

    # ----------------
    # 1. RIM
    # ----------------
    if d <= R_RIM:
        return "Rim"

    # ----------------
    # 2. SHORT MID (PAINT)
    # ----------------
    if d <= R_PAINT_EDGE:
        if a > 45:
            return "Paint (Non-Rim) Left"
        elif a >= -45:
            return "Paint (Non-Rim) Middle"
        else:
            return "Paint (Non-Rim) Right"

    # ----------------
    # 3. LONG MIDRANGE (INSIDE 3PT LINE)
    # ----------------
    if d <= R_3_EDGE:
        if a > ANGLE_CORNER:  # ~67 degrees
            return "Left Mid Low"
        elif a > ANGLE_WING:  # ~22 degrees
            return "Left Mid"
        elif a >= -ANGLE_WING:
            return "Top Mid"
        elif a >= -ANGLE_CORNER:
            return "Right Mid"
        else:
            return "Right Mid Low"

    # ----------------
    # 4. THREES (OUTSIDE 3PT LINE)
    # ----------------
    # d > R_3_EDGE
    if a > ANGLE_CORNER:
        return "Left Corner 3"
    elif a > ANGLE_WING:
        return "Left Wing 3"
    elif a >= -ANGLE_WING:
        return "Top 3"
    elif a >= -ANGLE_CORNER:
        return "Right Wing 3"
    else:
        return "Right Corner 3"
    

def assign_zone_sized(row, zone_size="small"):
    """Zone assignment that respects the selected zone granularity."""
    d = row["dist"]
    a = row["angle"]
 
    if d <= R_RIM:
        return "Rim"
 
    if zone_size == "large":
        if d <= R_PAINT_EDGE:
            return "Paint"
        if d <= R_3_EDGE:
            return "Midrange"
        return "Three"
 
    if zone_size == "medium":
        if d <= R_PAINT_EDGE:
            return "Paint" #if a >= 0 else "Paint Right"
        if d <= R_3_EDGE:
            if a > 45:
                return "Mid Left"
            elif a >= -45:
                return "Mid Middle"
            else:
                return "Mid Right"
        if a > 45:
            return "3P Left"
        elif a >= -45:
            return "3P Middle"
        else:
            return "3P Right"
 
    # small → fall through to existing logic
    return assign_zone(row)


def reconcile_zone_with_shot_range(df):
    """
    Ensures mid-range vs 3PT consistency using shot_range.
    Paint/Rim shots are never modified.
    """

    df = df.copy()

    # Normalize shot_range just in case
    df["shot_range"] = (
        df["shot_range"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
    )

    # ----------------------------
    # Case 1: Zone says 3P, range says mid
    # ----------------------------
    mask_false_three = (
        df["zone"].isin(THREE_TO_MID.keys()) &
        (df["shot_range"] == "mid-range")
    )

    df.loc[mask_false_three, "zone"] = (
        df.loc[mask_false_three, "zone"]
        .map(THREE_TO_MID)
    )

    # ----------------------------
    # Case 2: Zone says mid, range says 3P
    # ----------------------------
    mask_false_mid = (
        df["zone"].isin(MID_TO_THREE.keys()) &
        (df["shot_range"] == "3pt")
    )

    df.loc[mask_false_mid, "zone"] = (
        df.loc[mask_false_mid, "zone"]
        .map(MID_TO_THREE)
    )

    return df


def reconcile_zone_sized(df, zone_size="small"):
    """Zone reconciliation using size-specific three↔mid maps."""
    df = df.copy()
    df["shot_range"] = (
        df["shot_range"].str.lower().str.replace(" ", "-", regex=False)
    )
 
    config = ZONE_CONFIG[zone_size]
    t2m = config["three_to_mid"]
    m2t = config["mid_to_three"]
 
    mask_false_three = (
        df["zone"].isin(t2m.keys()) & (df["shot_range"] == "mid-range")
    )
    df.loc[mask_false_three, "zone"] = (
        df.loc[mask_false_three, "zone"].map(t2m)
    )
 
    mask_false_mid = (
        df["zone"].isin(m2t.keys()) & (df["shot_range"] == "3pt")
    )
    df.loc[mask_false_mid, "zone"] = (
        df.loc[mask_false_mid, "zone"].map(m2t)
    )
 
    return df


def zone_color(pct, zone):
    """
    Returns a color based on zone-specific shooting percentage ranges.
    Darker = better for that shot type.
    """

    family = ZONE_FAMILY.get(zone)

    # fallback (should never hit, but safe)
    if family not in ZONE_PCT_RANGES:
        return sample_colorscale("peach", 0.0)[0]  # âœ… changed to 0.0 for lightest

    lo, hi = ZONE_PCT_RANGES[family]

    # normalize within family range
    t = (pct - lo) / (hi - lo)

    # allow outside range but clip for color stability
    t = np.clip(t, 0.0, 1.0)

    return sample_colorscale("peach", t)[0]



def zone_color(pct, zone, zone_family_map=None, pct_ranges=None):
    """
    Color based on zone-specific FG% ranges.
    Accepts optional zone_family_map for different zone sizes, and
    pct_ranges from zone_pct_ranges() for the selected season.
    """
    if zone_family_map is None:
        zone_family_map = ZONE_FAMILY
    if pct_ranges is None:
        pct_ranges = ZONE_PCT_RANGES
 
    family = zone_family_map.get(zone)
 
    if family not in pct_ranges:
        return sample_colorscale("peach", 0.0)[0]
 
    lo, hi = pct_ranges[family]
    t = np.clip((pct - lo) / (hi - lo), 0.0, 1.0)
    return sample_colorscale("peach", t)[0]




def add_zone_dividers(fig):
    raw_lines = [
        (0, 6, 0, 39),
        (-8, 6, 8, 6),
        (-12, 22, 12, 22),
        (-8, 12, -22, 18),
        (8, 12, 22, 18),
    ]

    for x0, y0, x1, y1 in raw_lines:
        xr0, yr0 = rotate_for_display(x0, y0)
        xr1, yr1 = rotate_for_display(x1, y1)

        fig.add_shape(
            type="line",
            x0=xr0, y0=yr0,
            x1=xr1, y1=yr1,
            line=dict(color=THEME["text_secondary"], width=3),
            layer="above"
        )


import re

def rotate_path(path_str):
    """
    Rotate an SVG path string using rotate_for_display().
    Assumes path consists of M/L/Z commands with x,y pairs.
    """
    tokens = re.findall(r"[MLZ]|-?\d+\.?\d*", path_str)
    out = []

    i = 0
    cmd = None

    while i < len(tokens):
        tok = tokens[i]

        if tok in ("M", "L", "Z"):
            cmd = tok
            out.append(tok)
            i += 1
            continue

        # numeric x,y pair
        x = float(tok)
        y = float(tokens[i + 1])

        xr, yr = rotate_for_display(x, y)
        out.append(f"{xr:.3f}")
        out.append(f"{yr:.3f}")

        i += 2

    return " ".join(out)

def add_chart_subtitle(fig, fg_line, pps_line, astd_line):
    # closer to title (title is at y=0.98)
    y1 = 0.99
    y2 = 0.94
    y3 = 0.89

    common_font = dict(
        family="Funnel Display",
        color=THEME["text_secondary"]
    )

    fig.add_annotation(
        x=0.99, y=y1,
        xref="paper", yref="paper",
        text=fg_line,           # no bold
        showarrow=False,
        font=dict(**common_font, size=13),
        align="right"
    )

    fig.add_annotation(
        x=0.99, y=y2,
        xref="paper", yref="paper",
        text=pps_line,
        showarrow=False,
        font=dict(**common_font, size=13),
        align="right"
    )

    fig.add_annotation(
            x=0.99, y=y3,
            xref="paper", yref="paper",
            text=astd_line,
            showarrow=False,
            font=dict(**common_font, size=13),
            align="right"
        )
    

def add_signature(fig):
    # closer to title (title is at y=0.98)
    y1 = 0
    common_font = dict(
        family="Funnel Display",
        color=THEME["text_secondary"]
    )
    fig.add_annotation(
        x=0, y=y1,
        xref="paper", yref="paper",
        text='cbbshotcharts.com',           # no bold
        showarrow=False,
        font=dict(**common_font, size=11),
        align="left"
    )

SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}

# def last_name_clean(name):
#     parts = name.replace(",", "").split()
#     if parts[-1].lower() in SUFFIXES:
#         return parts[0][0] + r". " + parts[-2]
#     return parts[0][0] + r". " + parts[-1]

# def format_lineup_label(lineup):
#     last_names = [last_name_clean(p) for p in lineup]
#     return " · ".join(last_names)


def last_name_clean(name):
    parts = name.replace(",", "").split()
    if parts[-1].lower() in SUFFIXES:
        return parts[0], parts[-2]
    return parts[0], parts[-1]


def disambiguate_names(players):
    """
    Return a dict mapping each player's full name to a distinct short label.
    Starts with 'F. Last' and progressively reveals more of the first name
    until all labels are unique.
    """
    first_names = {}
    last_names = {}
    for p in players:
        first, last = last_name_clean(p)
        first_names[p] = first
        last_names[p] = last

    # Start with first initial
    labels = {p: f"{first_names[p][0]}. {last_names[p]}" for p in players}

    # Find collisions and expand first name until resolved
    max_len = max(len(first_names[p]) for p in players)
    for chars in range(2, max_len + 1):
        # Group players by their current label
        from collections import Counter
        counts = Counter(labels.values())
        dupes = {label for label, count in counts.items() if count > 1}

        if not dupes:
            break

        for p in players:
            if labels[p] in dupes:
                prefix = first_names[p][:chars]
                # Use abbreviation style if still truncated, full name if complete
                if chars < len(first_names[p]):
                    labels[p] = f"{prefix}. {last_names[p]}"
                else:
                    labels[p] = f"{prefix} {last_names[p]}"

    return labels


def format_lineup_label(lineup):
    labels = disambiguate_names(lineup)
    return " · ".join(labels[p] for p in lineup)

def lineup_key(lineup):
    """Stable string key for Dash dropdown"""
    return "|".join(lineup)

def parse_lineup_key(key):
    return tuple(key.split("|"))


# --------------------------------------------------
# DASH APP
# --------------------------------------------------
app = Dash(__name__, 
           title="CBB Shot Charts",
           external_stylesheets=[dbc.themes.BOOTSTRAP])
# âœ… Add custom meta tags for iOS home screen icon
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <link rel="apple-touch-icon" href="/assets/apple-touch-icon.png">
        <meta name="apple-mobile-web-app-capable" content="yes">
        <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''
server = app.server  # for Render

# --------------------------------------------------
# DROPDOWN OPTIONS
# --------------------------------------------------
def make_team_options(teams):
    return [{"label": re.sub('Vanderbilt', 'Vanderbilt*', t), "value": t} for t in sorted(teams)]

# Filled in by update_selectors once the page loads; this is just the starting list
team_options = make_team_options(team_p5)

SELECTOR_STYLE = {
    "backgroundColor": THEME["bg_dropdown"],
    "color": THEME["text_primary"],
    "boxShadow": THEME["shadow_md"],
    "borderRadius": "10px",
    "fontWeight": "600",
}

_SEASON_START, _SEASON_END = dl.season_dates(dl.CURRENT_SEASON)

# --------------------------------------------------
# LAYOUT (MOBILE-FIRST)
# --------------------------------------------------
app.layout = dbc.Container(
    fluid=True,
    style={
        "backgroundColor": THEME["bg_app"],#"#ededed",
        "minHeight": "100vh",
        "paddingBottom": "40px",
       # "fontFamily": "'Funnel Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
    },

    children=[

        dbc.Row(
            dbc.Col(
                [
                    html.H3(
                        "CBB Shot Charts",
                        className="text-center",
                        style={
                            "marginBottom": "1px",
                            "marginTop": "4px",
                            "display": "flex",
                            "justifyContent": "center",
                            "alignItems": "center",
                            "gap": "6px",
                            "color":THEME['text_primary']
                        }
                    ),

                    html.Div(
                        f"{dl.season_label(dl.CURRENT_SEASON)} · Men's",
                        id="season-subtitle",
                        className="text-center",
                        style={
                            "fontSize": "12.5px",
                            "color": THEME["text_secondary"],
                            "marginTop": "0",
                        }
                    ),
                    html.Div(
                        id="data-updated",
                        className="text-center",
                        style={
                            "fontSize": "11px",
                            "color": THEME["text_muted"],
                            "marginTop": "2px",
                        }
                    ),

                ],
            )
        ),

        html.Hr(style={
                "borderColor": THEME["divider"],
                "opacity": 1,
                "margin": "12px 0",
                "marginBottom": '2px'
            }),

        dbc.Row(dbc.Col(
            html.Div(id="title-text", className="my-3", style={"margin": "0"}),
            style={"margin": "0"}
        )),

        dbc.Row(
            dbc.Col(
                html.Div(
                    [
                        dcc.Dropdown(
                            id="gender-dd",
                            options=[{"label": v, "value": k} for k, v in dl.GENDERS.items()],
                            value="mbb",
                            clearable=False,
                            searchable=False,
                            style={**SELECTOR_STYLE, "flex": "1"},
                        ),
                        dcc.Dropdown(
                            id="season-dd",
                            options=[{"label": dl.season_label(y), "value": y} for y in dl.SEASONS],
                            value=dl.CURRENT_SEASON,
                            clearable=False,
                            searchable=False,
                            style={**SELECTOR_STYLE, "flex": "1"},
                        ),
                    ],
                    style={
                        "display": "flex",
                        "gap": "10px",
                        "maxWidth": "360px",
                        "margin": "0 auto 10px auto",
                    },
                ),
                width=12,
            )
        ),

        dbc.Row(
            dbc.Col([
                dcc.Dropdown(
                    id="team-dd",
                    options=team_options,
                    value="Wisconsin",
                    clearable=False,
                    placeholder="Select team",
                    style={
                        "maxWidth": "360px",
                        "margin": "0 auto",
                        "backgroundColor": THEME["bg_dropdown"],
                        "color": THEME["text_primary"],
                        "boxShadow": THEME["shadow_md"],
                        "borderRadius": "10px",
                        "fontWeight": "600",
                    }
                ),
                html.Div(
                    "",
                    id='vanderbilt-asterisk',
                    style={
                        "fontSize": "14px",
                        "fontWeight": 600,
                        "color": THEME["text_secondary"],
                        "marginBottom": "8px",
                        "marginTop": "5px",
                        "textAlign": "center",
                        "maxWidth": "360px",  # âœ… match dropdown width
                        "margin": "3px auto 0 auto",  # âœ… center it
                    }
                ),
            ], width=12),
            className="mb-4"
        ),

        

        dbc.Row([
            dbc.Col(
                html.Div(
                    dbc.Accordion(
                        [
                            dbc.AccordionItem(
                                dbc.Row(justify="center",
                                    children=[
                                        dbc.Col(
                                            dcc.Dropdown(
                                                id="player-dd",
                                                multi=True,
                                                placeholder="Shooter",
                                                style={
                                                    "fontSize": "14px",
                                                    "backgroundColor": THEME["bg_dropdown"],
                                                    "color": THEME["text_primary"],
                                                    #"boxShadow": THEME["shadow_sm"],
                                                    "borderRadius": "10px",
                                                    "fontWeight": "600",
                                                },
                                            ),
                                            #xs=9, md=10
                                            width=9
                                        ),
                                        dbc.Col(
                                            dbc.Button(
                                                "Clear", 
                                                id="reset-button", 
                                                color="secondary", 
                                                className="bi bi-alarm py-0 px-1",  # âœ… full width of column
                                                size='sm'
                                            ),
                                            #xs=3, md=2,
                                            width=3,
                                            className="d-flex align-items-center"
                                            #className="px-3"  # âœ… adds padding on sides
                                        ),
                                        
                                        dbc.Col(
                                            dcc.Dropdown(
                                                id="half-dd",
                                                multi=True,
                                                placeholder="Half",
                                                style={
                                                    "fontSize": "14px",
                                                    "backgroundColor": THEME["bg_dropdown"],
                                                    "color": THEME["text_primary"],
                                                    #"boxShadow": THEME["shadow_sm"],
                                                    "borderRadius": "10px",
                                                    "fontWeight": "600",
                                                },
                                            ),
                                            xs=6, md=6
                                        ),
                                        
                                        dbc.Col(
                                            dcc.Dropdown(
                                                id="quad-dd",
                                                options=['Q1A', 'Q1B', 'Q2', 'Q3', 'Q4'],
                                                multi=True,
                                                placeholder="Quad",
                                                style={
                                                    "fontSize": "14px",
                                                    "backgroundColor": THEME["bg_dropdown"],
                                                    "color": THEME["text_primary"],
                                                    #"boxShadow": THEME["shadow_sm"],
                                                    "borderRadius": "10px",
                                                    "fontWeight": "600",
                                                },
                                            ),
                                            xs=6, md=6
                                        ),
                                        dbc.Col(
                                            dcc.Dropdown(
                                                id="opp-dd",
                                                multi=True,
                                                placeholder="Opponent",
                                                style={
                                                    "fontSize": "14px",
                                                    "backgroundColor": THEME["bg_dropdown"],
                                                    "color": THEME["text_primary"],
                                                    #"boxShadow": THEME["shadow_sm"],
                                                    "borderRadius": "10px",
                                                    "fontWeight": "600",
                                                },
                                            ),
                                            xs=6, md=6
                                        ),
                                        dbc.Col(
                                            dcc.Dropdown(
                                                id="loc-dd",
                                                options=['Home', 'Away', 'Neutral'],
                                                multi=True,
                                                placeholder="Location",
                                                style={
                                                    "fontSize": "14px",
                                                    "backgroundColor": THEME["bg_dropdown"],
                                                    "color": THEME["text_primary"],
                                                    #"boxShadow": THEME["shadow_sm"],
                                                    "borderRadius": "10px",
                                                    "fontWeight": "600",
                                                },
                                            ),
                                            xs=6, md=6
                                        ),
                                        dbc.Col([
                                            dcc.Dropdown(
                                                id="shot-type-dd",
                                                options=[{"label": st, "value": st} for st in SHOT_TYPE_OPTIONS],
                                                multi=True,
                                                placeholder="Shot Type",
                                                style={
                                                    "fontSize": "14px",
                                                    "backgroundColor": THEME["bg_dropdown"],
                                                    "color": THEME["text_primary"],
                                                    #"boxShadow": THEME["shadow_sm"],
                                                    "borderRadius": "10px",
                                                    "fontWeight": "600",
                                                },
                                            ),

                                            html.Div(
                                                    "*Shot types from NCAA PBP tracking are not 100% accurate",
                                                    style={
                                                        "fontSize": "11px",
                                                        "fontWeight": 600,
                                                        "color": THEME["text_secondary"],
                                                        "marginBottom": "12px",
                                                        "marginTop": "5px",
                                                        "textAlign": "left"
                                                    }
                                                            ),

                                                            
                                                            ],
                                            xs=12, md=12  # full width
                                        ),
                                        html.Hr(style={'marginBottom':'5px'}),
                                            html.Div(
                                                "Get shots while specific lineups are on the court",
                                                style={
                                                    "fontSize": "14px",
                                                    "fontWeight": 600,
                                                    "color": THEME["text_secondary"],
                                                    "marginBottom": "0px",
                                                    "marginTop": "0px",
                                                    "textAlign": "center"
                                                }
                                            ),
                                            dcc.Dropdown(
                                                id="lineup-dd",
                                                multi=False,
                                                placeholder="Select 5-man lineup",
                                                style={
                                                    "fontSize": "13px",
                                                    "backgroundColor": THEME["bg_dropdown"],
                                                    "color": THEME["text_secondary"],
                                                    #"boxShadow": THEME["shadow_sm"],
                                                    "borderRadius": "10px",
                                                    "fontWeight": "600",
                                                },
                                                optionHeight=75,
                                            ),
                                            html.Hr(style={'marginBottom':'5px', 'marginTop':'20px'}),
                                            html.Div(
                                                        "Get shots while players are ON or OFF the court",
                                                        style={
                                                            "fontSize": "14px",
                                                            "fontWeight": 600,
                                                            "color": THEME["text_secondary"],
                                                            "marginBottom": "0px",
                                                            "marginTop": "0px",
                                                            "textAlign": "center"
                                                        }
                                                    ),
                                            dbc.Col(
                                                [
                                                    dcc.Dropdown(
                                                        id="on-court-dd",
                                                        multi=True,
                                                        placeholder="Player(s) ON court",
                                                        style={
                                                            "fontSize": "14px",
                                                            "backgroundColor": THEME["bg_dropdown"],
                                                            "color": THEME["text_secondary"],
                                                            #"boxShadow": THEME["shadow_md"],
                                                            "borderRadius": "10px",
                                                            "fontWeight": "600",
                                                        },
                                                    ),
                                                ],
                                                width = 12
                                            ),
                                            dbc.Col(
                                                [
                                                    dcc.Dropdown(
                                                        id="off-court-dd",
                                                        multi=True,
                                                        placeholder="Player(s) OFF court",
                                                        style={
                                                            "fontSize": "14px",
                                                            "backgroundColor": THEME["bg_dropdown"],
                                                            "color": THEME["text_primary"],
                                                            #"boxShadow": THEME["shadow_md"],
                                                            "borderRadius": "10px",
                                                            "fontWeight": "600",
                                                        },
                                                    ),
                                                ],
                                                width = 12
                                            ),

                                            html.Hr(style={'marginBottom':'5px', 'marginTop':'20px'}),
                                            html.Div(
                                                        "Show games in range",
                                                        style={
                                                            "fontSize": "14px",
                                                            "fontWeight": 600,
                                                            "color": THEME["text_secondary"],
                                                            "marginBottom": "0px",
                                                            "marginTop": "0px",
                                                            "textAlign": "center"
                                                        }
                                                    ),

                                            dbc.Col(
                                                    dcc.DatePickerRange(
                                                        id="date-range",
                                                        start_date=_SEASON_START.date(),
                                                        end_date=_SEASON_END.date(),
                                                        min_date_allowed=_SEASON_START.date(),
                                                        max_date_allowed=_SEASON_END.date(),
                                                        display_format="MMM. D",
                                                        #placeholder="Date Range",
                                                        style={
                                                            "fontSize": "12px",
                                                        },
                                                        className="dark-date-picker",
                                                    ),
                                                    xs=12, md=12,
                                                    className="d-flex justify-content-center"
                                                    
                                                ),
                                                dbc.Col(
                                                    html.Div(
                                                        dbc.Checkbox(
                                                            id="exclude-non-d1",
                                                            label="Exclude games vs non-D1",
                                                            inputStyle={
                                                                "marginRight": "8px",
                                                                "transform": "scale(1.25)",   # ðŸ”¹ increase checkbox size
                                                                "cursor": "pointer",
                                                                "color":'black'
                                                            },
                                                            labelStyle={
                                                                "cursor": "pointer"
                                                            },
                                                            value=True,   # âœ… default checked
                                                            #inputStyle={"marginRight": "8px"},
                                                        ),
                                                        style={
                                                            "display": "flex",
                                                            "alignItems": "center",
                                                            "justifyContent": "center",
                                                            "gap": "6px",
                                                            "fontSize": "14px",
                                                            "color": THEME["text_secondary"],
                                                            "marginBottom": "5px",
                                                            "marginTop": "10px",
                                                        }
                                                    ),
                                                    xs=12
                                                ),
                                        html.Br(),
                                    ],
                                    className="g-2"
                                ),
                                title="Filters",
                            )
                        ],
                        start_collapsed=True,
                        flush=True,
                        className="filters-accordion",
                        style={# "maxWidth": "300px",   # mobile default
                                "margin": "0 auto",
                                #"maxWidth": "400px",
                                #"borderRadius": "10px",
                                "boxShadow": "0 6px 16px rgba(0,0,0,0.7)",
                                "borderRadius": "14px",
                                "backgroundColor": THEME['bg_panel'],}
                    ),
                    className="filters-wrap mb-3",
                    style={
                        #"maxWidth": "800px",   # mobile default
                        "margin": "0 auto",
                        "boxShadow": THEME["shadow_md"],#"0 6px 18px rgba(0,0,0,0.22)",
                        "borderRadius": "14px",
                        "backgroundColor": THEME['bg_panel'],
                         #"borderRadius": "10px",
                        #"overflow": "auto",   # ðŸ”´ REQUIRED for rounding to clip children
                    }
                ),
                xs=9, md=5, lg=4
            ),
            ], 
            justify='center'
        ),

        dbc.RadioItems(
            id="view-mode",
            options=[
                {"label": "Shots", "value": "shots"},
                {"label": "Zones", "value": "zones"},
                {"label": "Hex", "value": "hexagons"},
                {"label": "Heat", "value": "heatmap"},
            ],
            value="shots",
            inline=True,
            #button=True,
            className="d-flex justify-content-center mb-2",
            inputClassName="btn-check",
            labelClassName="btn btn-outline-dark view-mode-btn",
            labelCheckedClassName="btn btn-dark shadow view-mode-btn"
        ),

        # ---- Zone size sub-selector ----
        html.Div(
            id="zone-size-wrapper",
            children=[
                dbc.RadioItems(
                    id="zone-size-dd",
                    options=[
                        {"label": "Small", "value": "small"},
                        {"label": "Medium", "value": "medium"},
                        {"label": "Large", "value": "large"},
                    ],
                    value="medium",
                    inline=True,
                    className="d-flex justify-content-center mb-1",
                    inputClassName="btn-check",
                    labelClassName="btn btn-outline-secondary btn-sm zone-size-btn",
                    labelCheckedClassName="btn btn-secondary btn-sm shadow zone-size-btn",
                    style={"marginTop": "6px"},
                ),
            ],
            style={"display": "none"},  # hidden until "Zones" is selected
        ),
 
        html.Hr(style={
            "borderColor": THEME["divider"],
            "opacity": 1,
            "margin": "12px 0"
        }),

        dbc.Row(
                [
                    dbc.Col([
                        html.Div(id="offense-title", className="text-center mb-2"),
                        html.Div(
                            dcc.Loading(
                                id="loading-2",
                                type="cube",             # Spinner type
                                color="#a32fba",       # Spinner color (can use your THEME colors)
                                fullscreen=False,        # Set to True for fullscreen overlay
                                parent_style={},         # Style the loading container
                                style={},                # Style the spinner itself
                                className="",            # Add custom CSS class
                                debug=False,             # Show loading state in console
                                children=[
                                dcc.Graph(
                                    id="offense-chart",
                                    config={"displayModeBar": False,
                                            "scrollZoom": False},
                                    style={
                                        "height": "40vh",
                                        "minHeight": "270px",
                                        #"paper_bgcolor":"#f8f8f8",
                                        #"plot":"#f8f8f8",
                                    }
                                )]
                            ),
                            style={
                                "background": THEME["bg_panel"],
                                "borderRadius": "14px",
                                "boxShadow": THEME["shadow_lg"],
                                "padding": "5px"
                            }
                        ),
                        html.Div(id="offense-shot-stats", className="mt-2"),
                        ],
                        xs=12, md=6,
                    ),

                    dbc.Col([
                        html.Div(id="defense-title", className="text-center mb-2"),
                        html.Div(
                            dcc.Loading(
                                id="loading-1",
                                type="cube",             # Spinner type
                                color="#a32fba",       # Spinner color (can use your THEME colors)
                                fullscreen=False,        # Set to True for fullscreen overlay
                                parent_style={},         # Style the loading container
                                style={},                # Style the spinner itself
                                className="",            # Add custom CSS class
                                debug=False,             # Show loading state in console
                                children=[
                                    dcc.Graph(
                                    id="defense-chart",
                                    config={"displayModeBar": False},
                                    style={
                                        "height": "40vh",
                                        "minHeight": "270px",
                                    # "paper_bgcolor":"#f8f8f8",
                                        #"plot":"#f8f8f8",
                                    }
                                    )
                                ],  
                                
                            ),
                            style={
                                "background": THEME["bg_panel"],
                                "borderRadius": "14px",
                                "boxShadow": THEME["shadow_lg"],
                                "padding": "5px"
                            }
                        ),
                        html.Div(id="defense-shot-stats", className="mt-2"),
                        ],
                        xs=12, md=6,
                    ),
                ],
                className="gy-4"   # ðŸ‘ˆ adds vertical spacing on mobile
            ),

            html.Br(),
            html.Hr(style={
                "borderColor": THEME["divider"],
                "opacity": 1,
                "margin": "12px 0"
            }),

            html.Div(
                [
                    html.Span(
                        "Data source: ",
                        style={"marginRight": "4px"}
                    ),
                    html.A(
                        "stats.ncaa.org",
                        href="https://stats.ncaa.org/",
                        target="_blank",
                        style={"marginRight": "4px"}
                    ),

                    html.Span("|", style={"margin": "0 8px"}),

                    html.Span(
                        "Built by ",
                        style={"marginRight": "4px"}
                    ),
                    html.A(
                        "@smur_cbb",
                        href="https://x.com/smur_cbb",
                        target="_blank"
                    )
                ],
                style={
                    "textAlign": "center",
                    "fontSize": "12px",
                    "color": THEME["text_muted"],
                    "paddingBottom": "12px"
                }
            ),

            html.Br(),



])


# --------------------------------------------------
# CALLBACK
# --------------------------------------------------
@app.callback(
    Output("offense-chart", "figure"),
    Output("defense-chart", "figure"),
    Output("title-text", "children"),
    Output("offense-title", "children"),
    Output("defense-title", "children"),
    Output("offense-shot-stats", "children"),
    Output("defense-shot-stats", "children"),
    Output("vanderbilt-asterisk", "children"),
    
    Input("team-dd", "value"),
    Input("view-mode", "value"),
    Input("player-dd", "value"),
    Input("half-dd", "value"),
    Input("opp-dd", "value"),
    Input("loc-dd", "value"),
    Input("quad-dd", "value"),
    #Input("show-shot-stats", "value"),
    Input("exclude-non-d1", "value"),
    Input("lineup-dd", "value"),
    Input("on-court-dd", "value"),
    Input("off-court-dd", "value"),
    Input("shot-type-dd", "value"),
    Input("zone-size-dd", "value"),
    Input("date-range", "start_date"),
    Input("date-range", "end_date"),
    Input("gender-dd", "value"),
    Input("season-dd", "value"),
)

def update_charts(team, view_mode, players, halves, opps, loc, quad,
                  #show_stats,
                  exclude_non_d1, lineup,
                  on_players, off_players,
                  shot_types, zone_size,
                  date_start, date_end,
                  gender, season):

    off_title = "Offense"
    def_title = "Defense"

    # Load correct team-season
    dff = load_team_data(team, gender, season)
    bands = dl.avg_bands(gender, season)
    zone_ranges = zone_pct_ranges(gender, season)
    season_start, season_end = dl.season_dates(season)

    if team == 'Vanderbilt':
        vandy_text = '*Shots for Vanderbilt at home are not fully accurate; the extra hardwood around the court obstructs the shot tracking.'
    else:
        vandy_text = ''

    # exclude non-D1 opponents if checked
    if exclude_non_d1:
        dff = dff[dff["nond1"] == False]

    # --------------------------------------------------
    # DATE RANGE FILTER
    # --------------------------------------------------
    if "game_date" in dff.columns:
        if date_start:
            dff = dff[dff["game_date"] >= pd.to_datetime(date_start)]
        if date_end:
            dff = dff[dff["game_date"] <= pd.to_datetime(date_end)]
        if date_start or date_end:
            start_str = pd.to_datetime(date_start).strftime("%b. %-d") if date_start else "start"
            end_str = pd.to_datetime(date_end).strftime("%b. %-d") if date_end else "now"
            first_str = season_start.strftime("%b. %-d")
            last_str = season_end.strftime("%b. %-d")
            if start_str == "start":
                start_str = first_str
            if end_str == "now":
                end_str = last_str
            if (start_str != first_str) or (end_str != last_str):
                if (start_str == first_str):
                    off_title += f" | Games through {end_str}"
                    def_title += f" | Games through {end_str}"
                elif (end_str == last_str):
                    off_title += f" | Games after {start_str}"
                    def_title += f" | Games after {start_str}"
                else:
                    off_title += f" | {start_str}–{end_str}"
                    def_title += f" | {start_str}–{end_str}"

    if lineup:
        lineup_tuple = set(parse_lineup_key(lineup))
        dff = dff[
            dff["lineup"].apply(lambda x: isinstance(x, tuple) and set(x) == lineup_tuple)
        ]

    # --------------------------------------------------
    # ON / OFF COURT FILTER
    # --------------------------------------------------
    if on_players:
        on_set = set(on_players)
        dff = dff[
            dff["lineup"].apply(
                lambda lu: isinstance(lu, tuple) and on_set.issubset(set(lu))
            )
        ]
    
    if off_players:
        off_set = set(off_players)
        dff = dff[
            dff["lineup"].apply(
                lambda lu: isinstance(lu, tuple) and off_set.isdisjoint(set(lu))
            )
        ]

    # REMOVE FREE THROWS
    if "shot_range" in dff.columns:
        #print("Dup shot id", dff['shot_id'].duplicated().sum())
        dff = dff[~dff["shot_range"].str.lower().isin(["freethrow"])]
        dff = dff.drop_duplicates(subset=['shot_id'])
        # after FT removal & dedupe
        dff["is_three"] = dff["shot_range"].str.lower().eq("3pt")


    dff.loc[dff['Quad'].isna(), 'Quad'] = 'Q4'
    dff.loc[dff['Quad'].str.strip()=='', 'Quad'] = 'Q4'

    dff['opponent'] = dff['opponent'].fillna('Non-D1')

    LOGO_DF['Team'] = LOGO_DF['Team'].str.strip()
    temp = pd.DataFrame([team], columns=['tm'])
    temp2 = formatNames(ncaa=temp, col='tm')

    team_logo_str = temp2['tm'].iloc[0]
    team_logo_str = re.sub(' State$', ' St.', team_logo_str)
    team_logo = LOGO_DF.loc[LOGO_DF["Team"] == team_logo_str, "Logo"]

    try: team_logo = team_logo.iloc[0]
    except: team_logo = "logos/unknown.png"

    if team == 'Miami (FL)': team_logo = "logos/Miami-FL-Hurricanes.png"
    elif team == 'Boston U.': team_logo = "logos/Boston-U-Terriers.png"
    elif team == 'California Baptist': team_logo = "logos/Cal-Baptist-Lancers.png"
    elif team == 'FIU': team_logo = "logos/Florida-International-Panthers.png"
    elif team == 'West Virginia': team_logo = "logos/west-virginia-mountaineers.png"
    elif team == 'Southeast Mo. St.': team_logo = "logos/southeast-missouri-state-redhawks.png"
    elif team == 'Purdue Fort Wayne': team_logo = "logos/Purdue-FW-Mastodons.png"
    elif team == 'Saint Francis': team_logo = "logos/saint-francis-pa-red-flash.png"
    elif team == 'Little Rock': team_logo = "logos/little-rock-trojans.png"
    elif team == 'San Diego': team_logo = "logos/San-Diego-Toreros.png"
    elif team == 'George Washington': team_logo = "logos/George-Washington-Revolutionaries.png"
    elif team == 'New Haven': team_logo = "logos/new-haven-chargers.png"
    elif team == 'St. Bonaventure': team_logo = "logos/Saint-Bonaventure-Bonnies.png"
    elif team == 'Hawaii': team_logo = "logos/Hawaii-Rainbow-Warriors.png"
    elif team == 'Southern Ind.': team_logo = "logos/Southern-Indiana-Screaming-Eagles.png"
    elif team == 'Lindenwood': team_logo = "logos/Lindenwood-Lions.png"
    elif team == 'Le Moyne': team_logo = "logos/Le-Moyne-Dolphins.png"
    elif team == r'St. Thomas \(MN\)': team_logo = "logos/st-thomas-mn-tommies.png"
    elif team == "Mount St. Mary's": team_logo = "logos/mount-saint-marys-mountaineers.png"
    elif team == 'Lehigh': team_logo = "logos/lehigh-mountain-hawks.png"
    elif team == 'West Ga.': team_logo = "logos/west-georgia-wolves.png"
    elif team == 'NC State': team_logo = "logos/NC-State-Wolfpack.png"
    elif team == 'UC San Diego': team_logo = "logos/UC-San-Diego-Tritons.png"
    elif team == 'UAB': team_logo = "logos/UAB-Blazers.png" 
    elif team == 'St. Bonaventure': team_logo = "logos/St.-Bonaventure-Bonnies.png"
    elif team == 'UMass Lowell': team_logo = "logos/UMass-Lowell.png"
    elif team == 'UIC': team_logo = "logos/Illinois-Chicago-Flames.png"
    elif team == 'UNC Greensboro': team_logo = "logos/UNCG.png"
    elif team == 'Loyola Maryland': team_logo = "logos/Loyola-Maryland-Greyhounds.png"
    elif team == 'UNCW': team_logo = "logos/UNC-Wilmington-Seahawks.png"
    elif team == 'UC Davis': team_logo = "logos/UC-Davis-Aggies.png"
    elif team == 'CSUN': team_logo = "logos/Cal-State-Northridge-Matadors.png"
    elif team == 'Milwaukee': team_logo = "logos/UW-Milwaukee-Panthers.png"
    elif team == 'Nicholls': team_logo = "logos/Nicholls-State-Colonels.png"
    elif team == 'Kansas City': team_logo = "logos/Kansas-City-Roos.png"
    elif team == 'IU Indy': team_logo = "logos/IU-indy-jaguars.png"
    elif team == 'Michigan': team_logo = "logos/michigan-wolverines.png"
    elif team == 'McNeese': team_logo = "logos/Mcneese-State-Cowboys.png"
    elif team == 'Miami (OH)': team_logo = "logos/Miami-Ohio-Redhawks.png"
    #elif team == 'St. John\'s \(NY\)': team_logo = "logos/St.-John's-Red-Storm.png"
    elif team == 'App State': team_logo = "logos/app-state-mountaineers.png"
    elif team == 'SIUE': team_logo = "logos/SIUE.png"
        
    if pd.isna(team_logo) or team_logo == "": team_logo = "/assets/logos/unknown.png"
    else: team_logo = f"/assets/{team_logo}"

    
    if halves: 
        dff = dff[dff[HALF_COL].isin(halves)]
        off_title = off_title + ' | ' + ', '.join(halves)
        def_title = def_title + ' | ' + ', '.join(halves)

    if opps: 
        dff = dff[dff[OPP_COL].isin(opps)]
        off_title = off_title + ' | Against: ' + ', '.join(opps)
        def_title = def_title + ' | Against: ' + ', '.join(opps)
    
    if loc: 
        dff = dff[dff['loc'].isin(loc)]
        off_title = off_title + ' | ' + ', '.join(loc) + ' games'
        def_title = def_title + ' | ' + ', '.join(loc) + ' games'

    if quad: 
        dff = dff[dff['Quad'].isin(quad)]
        off_title = off_title + ' | ' + ', '.join(quad) + ' games'
        def_title = def_title + ' | ' + ', '.join(quad) + ' games'
            
        off_title = re.sub('Q1A, Q1B', 'Q1', off_title)
        def_title = re.sub('Q1A, Q1B', 'Q1', def_title)
        off_title = re.sub('Q1A, Q2, Q1B', 'Q1, Q2', off_title)
        def_title = re.sub('Q1A, Q2, Q1B', 'Q1, Q2', def_title)

        off_title = re.sub('Q1B, Q1A', 'Q1', off_title)
        def_title = re.sub('Q1B, Q1A', 'Q1', def_title)
        off_title = re.sub('Q1B, Q2, Q1A', 'Q1, Q2', off_title)
        def_title = re.sub('Q1B, Q2, Q1A', 'Q1, Q2', def_title)

    if on_players:
        off_title += f" | ON: {', '.join(on_players)}"
        def_title += f" | ON: {', '.join(on_players)}"

    if off_players:
        off_title += f" | OFF: {', '.join(off_players)}"
        def_title += f" | OFF: {', '.join(off_players)}"

    # --------------------------------------------------
    # LINEUP TITLE ANNOTATION
    # --------------------------------------------------
    if lineup:
        lineup_tuple = parse_lineup_key(lineup)
        lineup_label = format_lineup_label(lineup_tuple)
    
        off_title += f" | Lineup: {lineup_label}"
        def_title += f" | Lineup: {lineup_label}"

    # --------------------------------------------------
    # SHOT TYPE FILTER
    # --------------------------------------------------
    if shot_types:
        # Build list of event type substrings to match
        search_terms = []
        for st in shot_types:
            mapping = SHOT_TYPE_MAPPING[st]
            if isinstance(mapping, list):
                search_terms.extend(mapping)
            else:
                search_terms.append(mapping)
        
        # Filter shots that contain ANY of the search terms
        mask = dff['event_type'].str.contains('|'.join(search_terms), case=False, na=False)
        dff = dff[mask]
        
        off_title += f" | Shot Type: {', '.join(shot_types)}"
        def_title += f" | Shot Type: {', '.join(shot_types)}"

    # --------------------------------------------------
    # ðŸš¨ SAFEGUARD: no shots after filtering
    # --------------------------------------------------
    if dff.empty:
        empty_fig = empty_shot_figure()

        return (
            empty_fig,
            empty_fig,
            team_title_with_logo(team, "Shot Charts", team_logo),
            chart_header(team, "Offense", team_logo, season),
            chart_header(team, "Defense", team_logo, season),
            [],   # no offense stats
            [],    # no defense stats
            vandy_text
        )

    # x_plot / y_plot come ready-made from data_loader

    off_df = dff[dff[OFF_DEF_COL] == "Offense"]
    def_df = dff[dff[OFF_DEF_COL] == "Defense"]

    # --------------------------------------------------
    # SHOOTER FILTER (apply per-side)
    # --------------------------------------------------
    if players:
        # normalize just in case
        players = [p.strip() for p in players if isinstance(p, str)]
    
        off_players = [p for p in players if p in set(off_df[PLAYER_COL].dropna().unique())]
        def_players = [p for p in players if p in set(def_df[PLAYER_COL].dropna().unique())]
    
        if off_players:
            off_df = off_df[off_df[PLAYER_COL].isin(off_players)]
            off_title += " | Shots by " + ", ".join(off_players)
    
        if def_players:
            def_df = def_df[def_df[PLAYER_COL].isin(def_players)]
            def_title += " - " + ", ".join(def_players)


        if off_df.empty and def_df.empty:
            empty_fig = empty_shot_figure()
            return (
                empty_fig,
                empty_fig,
                team_title_with_logo(team, "Shot Charts", team_logo),
                chart_header(team, "Offense", team_logo, season),
                chart_header(team, "Defense", team_logo, season),
                [],
                [],
                vandy_text
            )
        
        if off_df.empty:
            fig_off = empty_shot_figure("No OFFENSE shots match filters")
        else:
            if view_mode == "shots":
                fig_off = make_shot_chart(off_df, chart_title(team, "Offense", team_logo))
            elif view_mode == "hexagons":
                fig_off = make_hexagon_chart(off_df, chart_title(team, "Offense", team_logo), bands)
            elif view_mode == "heatmap":
                fig_off = make_heatmap_chart(off_df, chart_title(team, "Offense", team_logo))
            else:
                fig_off = make_zone_chart(off_df, chart_title(team, "Offense", team_logo), zone_size, zone_ranges)
        
        if def_df.empty:
            fig_def = empty_shot_figure("No DEFENSE shots match filters")
        else:
            if view_mode == "shots":
                fig_def = make_shot_chart(def_df, chart_title(team, "Defense", team_logo))
            elif view_mode == "hexagons":
                fig_def = make_hexagon_chart(def_df, chart_title(team, "Defense", team_logo), bands)
            elif view_mode == "heatmap":
                fig_def = make_heatmap_chart(def_df, chart_title(team, "Defense", team_logo))
            else:
                fig_def = make_zone_chart(def_df, chart_title(team, "Defense", team_logo), zone_size, zone_ranges)

        # If they picked only team shooters, don't change defense title at all
        # If they picked only opponent shooters, offense title stays unchanged


    if view_mode == "shots":
        fig_off = make_shot_chart(off_df, chart_title(team, "Offense", team_logo))
        fig_def = make_shot_chart(def_df, chart_title(team, "Defense", team_logo))
    elif view_mode == "hexagons":
        fig_off = make_hexagon_chart(off_df, chart_title(team, "Offense", team_logo), bands)
        fig_def = make_hexagon_chart(def_df, chart_title(team, "Defense", team_logo), bands)
    elif view_mode == "heatmap":
        fig_off = make_heatmap_chart(off_df, chart_title(team, "Offense", team_logo))
        fig_def = make_heatmap_chart(def_df, chart_title(team, "Defense", team_logo))
    else:  # zones
        fig_off = make_zone_chart(off_df, chart_title(team, "Offense", team_logo), zone_size, zone_ranges)
        fig_def = make_zone_chart(def_df, chart_title(team, "Defense", team_logo), zone_size, zone_ranges)

    fig_off.update_layout(
        xaxis_fixedrange=True,
        yaxis_fixedrange=True,
        dragmode=False
    )
    fig_def.update_layout(
        xaxis_fixedrange=True,
        yaxis_fixedrange=True,
        dragmode=False
    )

    stats = shot_breakdown_stats(off_df)

    show_stats_out_off = [

        # html.Div(
        #     "Shot Range",
        #     style={
        #         "textAlign": "center",
        #         "fontSize": "13px",
        #         "fontWeight": 600,
        #         "color": THEME["text_secondary"],
        #         "marginBottom": "6px",
        #         "letterSpacing": "0.04em",
        #         "textTransform": "uppercase"
        #     }
        # ),

        stat_row(
            [
                stat_card(
                    label=fg_label,
                    value=fg_val,
                    subvalue=f"{ast_val} Ast'd" if ast_val != "—" else "—",
                    sublabel=rng,
                )
                for (fg_label, fg_val), (_, ast_val), rng
                in zip(stats["fg"], stats["ast"], stats["ranges"])
            ]
        ),

        freq_bar(
            ["Rim", "S-Mid","L-Mid", "3P"],
            stats["freq_vals"]
        ),

        html.Hr(style={
            "borderColor": THEME["divider"],
            "opacity": 1,
            "margin": "12px 0"
        }),
    ]

    stats = shot_breakdown_stats(def_df)

    show_stats_out_def = [

        # html.Div(
        #     "Shot Range",
        #     style={
        #         "textAlign": "center",
        #         "fontSize": "13px",
        #         "fontWeight": 600,
        #         "color": THEME["text_secondary"],
        #         "marginBottom": "6px",
        #         "letterSpacing": "0.04em",
        #         "textTransform": "uppercase"
        #     }
        # ),

        stat_row(
            [
                stat_card(
                    label=fg_label,
                    value=fg_val,
                    subvalue=f"{ast_val} Ast'd" if ast_val != "—" else "—",
                    sublabel=rng,
                )
                for (fg_label, fg_val), (_, ast_val), rng
                in zip(stats["fg"], stats["ast"], stats["ranges"])
            ]
        ),


        freq_bar(
            ["Rim", "S-Mid", "L-Mid", "3P"],
            stats["freq_vals"]
        ),

        html.Div(style={"height": "10px"}),

    ]

    return (
        fig_off,
        fig_def,
        team_title_with_logo(team, "Shot Charts", team_logo),
        chart_header(team, off_title, team_logo, season),
        chart_header(team, def_title, team_logo, season),
        show_stats_out_off,
        show_stats_out_def,
        vandy_text
        )



@app.callback(
    Output("player-dd", "options"),
    Output("half-dd", "options"),
    Output("opp-dd", "options"),
    Output("lineup-dd", "options"),
    Output("on-court-dd", "options"),
    Output("off-court-dd", "options"),
    Input("team-dd", "value"),
    Input("exclude-non-d1", "value"),
    Input("gender-dd", "value"),
    Input("season-dd", "value"),
)
def update_filter_options(team, exclude_non_d1, gender, season):

    dff = load_team_data(team, gender, season)

    size = dff.groupby('shooter', as_index=False).size()
    #print(dff.groupby('shooter').size())
    dff = dff.merge(size, on='shooter',how='left')
    dff = dff.sort_values('size', ascending=False)
    dff = dff.drop('size', axis=1)

    name_team = dff.loc[dff['team_name']==team, 'shooter'].unique()

    dff = load_team_data(team, gender, season)

    if exclude_non_d1:
        dff = dff[dff["nond1"] == False]
    names_opp = dff.loc[dff['team_name']!=team,  'shooter'].unique()

    player_opts = (
        [{"label": p, "value": p} for p in list(name_team)]
        + [{"label": "------ Opponents ↓ ------", "value": "__sep__", "disabled": True}]
        + [{"label": p, "value": p} for p in list(names_opp)]
    )


    periods = dff[[HALF_COL, "period_num"]].drop_duplicates().sort_values("period_num")
    half_opts = [{"label": h, "value": h} for h in periods[HALF_COL]]

    opp_opts = [
        {"label": o, "value": o}
        for o in sorted(dff[OPP_COL].dropna().unique())
    ]

    # ---- lineup options ----
    lineups = dff["lineup"].dropna().unique()

    
    # ---- lineup options ----
    # Count shots per lineup
    lu_counts = (
        dff.loc[dff["team_name"] == team].dropna(subset=["lineup"])
           .assign(lu_size=lambda x: x["lineup"].apply(len))
           .query("lu_size == 5")              # remove bad lineups
           .groupby("lineup")
           .size()
           .reset_index(name="shots")
    )
    
    # Shot counts per player (team only)
    player_shots = (
        dff[dff["team_name"] == team]
        .groupby("shooter")
        .size()
        .to_dict()
    )
    
    def order_lineup_players(lineup):
        return tuple(
            sorted(
                lineup,
                key=lambda p: player_shots.get(p, 0),
                reverse=True
            )
        )
    
    # Apply ordering
    lu_counts["lineup_ord"] = lu_counts["lineup"].apply(order_lineup_players)
    
    # Sort lineups by shots
    lu_counts = lu_counts.sort_values("shots", ascending=False)

    # Collect all players across all lineups and disambiguate
    all_players = list({p for lu in lu_counts["lineup_ord"] for p in lu})
    name_labels = disambiguate_names(all_players)

    def format_lineup_label_distinct(lineup):
        return " · ".join(name_labels[p] for p in lineup)

    lineup_opts = [
        {
            "label": f"{format_lineup_label_distinct(lu)}  ({shots} shots)",
            "value": lineup_key(lu)
        }
        for lu, shots in zip(lu_counts["lineup_ord"], lu_counts["shots"])
    ]
    
    # lineup_opts = [
    #     {
    #         "label": f"{format_lineup_label(lu)}  ({shots} shots)",
    #         "value": lineup_key(lu)
    #     }
    #     for lu, shots in zip(lu_counts["lineup_ord"], lu_counts["shots"])
    # ]


    # team_players = (
    #     dff.loc[dff["team_name"] == team, "shooter"]
    #     .dropna()
    #     .sort_values()
    #     .unique()
    # )
    
   # on_off_opts = [{"label": p, "value": p} for p in team_players]

    on_off_opts = [
        {"label": p, "value": p}
        #for p in (dff[PLAYER_COL].dropna().unique())
        for p in list(name_team)
    ]




    return (
    player_opts,
    half_opts,
    opp_opts,
    lineup_opts,
    on_off_opts,
    on_off_opts,
)


@app.callback(
    Output("zone-size-wrapper", "style"),
    Input("view-mode", "value"),
)
def toggle_zone_size_visibility(view_mode):
    if view_mode == "zones":
        return {"display": "block"}
    return {"display": "none"}



# --------------------------------------------------
# RESET BUTTON CALLBACK
# --------------------------------------------------
@app.callback(
    Output("player-dd", "value"),
    Output("half-dd", "value"),
    Output("opp-dd", "value"),
    Output("loc-dd", "value"),
    Output("quad-dd", "value"),
    Output("lineup-dd", "value"),
    Output("on-court-dd", "value"),
    Output("off-court-dd", "value"),
    Output("shot-type-dd", "value"),
    Output("date-range", "start_date"),
    Output("date-range", "end_date"),
    Output("date-range", "min_date_allowed"),
    Output("date-range", "max_date_allowed"),
    Output("date-range", "initial_visible_month"),
    Input("reset-button", "n_clicks"),
    Input("gender-dd", "value"),
    Input("season-dd", "value"),
    prevent_initial_call=True
)
def reset_filters(n_clicks, gender, season):
    """Clear all filters. Changing men's/women's or season also resets the date range."""
    start, end = dl.season_dates(season)
    if ctx.triggered_id == "reset-button":
        dates = (None, None)
    else:
        dates = (start.date(), end.date())
    return (None, None, None, None, None, None, None, None, None,
            *dates, start.date(), end.date(), start.date())


# --------------------------------------------------
# MEN'S / WOMEN'S AND SEASON
# --------------------------------------------------
@app.callback(
    Output("team-dd", "options"),
    Output("team-dd", "value"),
    Output("quad-dd", "options"),
    Output("half-dd", "placeholder"),
    Output("season-subtitle", "children"),
    Output("data-updated", "children"),
    Input("gender-dd", "value"),
    Input("season-dd", "value"),
    Input("team-dd", "value"),
)
def update_selectors(gender, season, team):
    """Team list, quads and labels for the selected men's/women's season."""
    teams = dl.team_list(gender, season)
    if team not in teams:
        team = "Wisconsin" if "Wisconsin" in teams else teams[0]
    return (
        make_team_options(teams),
        team,
        dl.QUAD_OPTIONS[gender],
        "Half" if gender == "mbb" else "Quarter",
        f"{dl.season_label(season)} · {dl.GENDERS[gender]}",
        data_updated_text(gender, season),
    )


def data_updated_text(gender, season):
    """e.g. 'Updated Dec 27, 7:24 AM CT · Games through Dec 26' (current season only)."""
    if season != dl.CURRENT_SEASON:
        return None
    built_at, last_game = dl.data_status(gender, season)
    parts = []
    if built_at is not None:
        local = built_at.tz_convert("America/Chicago")
        parts.append(f"Updated {local.strftime('%b %-d, %-I:%M %p')} CT")
    if pd.notna(last_game):
        parts.append(f"Games through {last_game.strftime('%b %-d')}")
    return " · ".join(parts)


# --------------------------------------------------
# MAIN
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=8051)
