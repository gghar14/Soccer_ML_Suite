# --- utils/helpers.py ---

import os
import re
import pandas as pd
from openpyxl.styles import PatternFill, Font
from pandas.api.types import is_numeric_dtype as _isnum, is_datetime64_any_dtype as _isdt
from sklearn.compose import ColumnTransformer as _CT
from sklearn.pipeline import Pipeline as _PP
from sklearn.preprocessing import OneHotEncoder as _OHE, StandardScaler as _SS
from sklearn.impute import SimpleImputer as _SI

LEAKY_FEATURES_EXACT = {
    'FTHG','FTAG','Score','Actual',
    'Home_Score','Away_Score','Fulltime_Home_Goals','Fulltime_Away_Goals','FT_Score',
    'HTHG','HTAG','HT_Score','HalfTime_Score'
}

def _make_onehot():
    """Return OneHotEncoder compatible with any sklearn version (sparse_output>=1.2, sparse<1.2)."""
    try:
        return _OHE(handle_unknown="ignore", sparse_output=False)  # sklearn >= 1.2
    except TypeError:
        return _OHE(handle_unknown="ignore", sparse=False)         # sklearn < 1.2

def _normcol(name: str) -> str:
    s = (name or "").lower()
    return re.sub(r"[^a-z0-9]+", "", s)

def ensure_canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or not hasattr(df, "columns"):
        return df
    cols = list(df.columns)

    # Teams
    if "HomeTeam" not in df.columns:
        cand = next((c for c in cols if _normcol(c) in ("hometeam", "hometeamname", "homeclub") or c == "Home Team"), None)
        if cand: df["HomeTeam"] = df[cand]

    if "AwayTeam" not in df.columns:
        cand = next((c for c in cols if _normcol(c) in ("awayteam", "awayteamname", "awayclub") or c == "Away Team"), None)
        if cand: df["AwayTeam"] = df[cand]

    # Date
    if "MatchDate" not in df.columns:
        cand = next((c for c in cols if _normcol(c) in ("matchdate", "date", "kickoff", "kickofftime", "matchtime")), None)
        if cand: df["MatchDate"] = df[cand]

    # Odds duplicates
    def _map_odds(canon, keys):
        if canon in df.columns: return
        for c in cols:
            lc = _normcol(c)
            if lc in keys and c in df.columns:
                df[canon] = df[c]
                return
    _map_odds("Home_Odds", ["homeodds", "home_odds", "psh", "b365h", "whh", "oh"])
    _map_odds("Draw_Odds", ["drawodds", "draw_odds", "psd", "b365d", "whd", "od"])
    _map_odds("Away_Odds", ["awayodds", "away_odds", "psa", "b365a", "wha", "oa"])

    return df

def strip_leaky_and_date_features(df: pd.DataFrame, feature_cols):
    """Return (safe_features, removed) without mutating df."""
    date_cols = {c for c in df.columns if _isdt(df[c])}
    safe, removed = [], []
    for c in feature_cols:
        cl = str(c).strip()
        if cl in LEAKY_FEATURES_EXACT or cl in date_cols:
            removed.append(cl)
        else:
            safe.append(cl)
    return safe, removed

def make_preprocessor_safe(X):
    num_cols = [c for c in X.columns if _isnum(X[c]) and not _isdt(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = _PP([('imp', _SI(strategy='median')), ('sc', _SS())])
    cat_pipe = _PP([('imp', _SI(strategy='most_frequent')), ('oh', _make_onehot())])
    return _CT([('num', num_pipe, num_cols), ('cat', cat_pipe, cat_cols)], remainder='drop')

def get_unique_filename(filepath):
    """Generate unique filename if file exists."""
    if not os.path.exists(filepath):
        return filepath
    base, ext = os.path.splitext(filepath)
    counter = 1
    while True:
        new_filepath = f"{base}_{counter}{ext}"
        if not os.path.exists(new_filepath):
            return new_filepath
        counter += 1

def _highlight_results_rows(ws, start_row):
    """Colour-code the four results rows (Stake, Return, Profit, ROI%) across all used columns."""
    try:
        fills = [
            PatternFill(start_color="DDEEFF", end_color="DDEEFF", fill_type="solid"),  # Stake
            PatternFill(start_color="E6FFEA", end_color="E6FFEA", fill_type="solid"),  # Return
            PatternFill(start_color="FFF3E0", end_color="FFF3E0", fill_type="solid"),  # Profit
            PatternFill(start_color="FFE6E6", end_color="FFE6E6", fill_type="solid"),  # ROI%
        ]
        last_col = ws.max_column
        for i, fill in enumerate(fills):
            row = start_row + i
            for col in range(1, last_col + 1):
                c = ws.cell(row=row, column=col)
                c.fill = fill
            ws.cell(row=row, column=1).font = Font(bold=True)
    except Exception as e:
        try:
            print(f"Row highlighting skipped: {e}")
        except Exception:
            pass