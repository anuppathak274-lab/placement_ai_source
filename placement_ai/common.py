"""Shared config, model loading, prediction, explanation and storage helpers."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DB_PATH = Path(os.environ.get("PLACEMENT_DB", DATA_DIR / "responses.db"))

BRANCHES = ["CSE", "IT", "ECE", "EEE", "Mechanical", "Civil"]

FEATURES = [
    "cgpa",
    "projects",
    "internships",
    "coding_hours",
    "communication",
    "certifications",
    "hackathons",
    "branch_code",
]

LABELS = {
    "cgpa": "CGPA",
    "projects": "Projects",
    "internships": "Internships",
    "coding_hours": "Coding practice (hrs/week)",
    "communication": "Communication skill (1-10)",
    "certifications": "Certifications",
    "hackathons": "Hackathons",
    "branch_code": "Branch",
}

# Allowed input ranges (also used to clamp audience submissions).
RANGES = {
    "cgpa": (5.0, 10.0),
    "projects": (0, 10),
    "internships": (0, 5),
    "coding_hours": (0, 40),
    "communication": (1, 10),
    "certifications": (0, 8),
    "hackathons": (0, 8),
    "branch_code": (0, len(BRANCHES) - 1),
}

INT_FEATURES = {"projects", "internships", "communication", "certifications", "hackathons", "branch_code"}


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #
def clean_profile(profile: dict) -> dict:
    """Clamp every feature into its allowed range and fix types."""
    out = {}
    for f in FEATURES:
        lo, hi = RANGES[f]
        v = float(profile[f])
        v = min(max(v, lo), hi)
        out[f] = int(round(v)) if f in INT_FEATURES else round(v, 2)
    return out


def to_frame(profile_or_df) -> pd.DataFrame:
    if isinstance(profile_or_df, dict):
        df = pd.DataFrame([profile_or_df])
    else:
        df = profile_or_df.copy()
    if "branch_code" not in df.columns and "branch" in df.columns:
        df["branch_code"] = df["branch"].map({b: i for i, b in enumerate(BRANCHES)})
    return df[FEATURES]


def display_value(feature: str, value) -> str:
    if feature == "branch_code":
        return BRANCHES[int(value)]
    if feature == "cgpa":
        return f"{float(value):.2f}"
    return str(int(round(float(value))))


# --------------------------------------------------------------------------- #
# Model bundle
# --------------------------------------------------------------------------- #
def load_bundle() -> dict:
    """Load trained models + metadata. Raises FileNotFoundError if not trained yet."""
    placed_path = MODEL_DIR / "placed.joblib"
    if not placed_path.exists():
        raise FileNotFoundError("Models not found. Run `python train.py` first.")
    return {
        "placed": joblib.load(placed_path),
        "product": joblib.load(MODEL_DIR / "product.joblib"),
        "meta": json.loads((MODEL_DIR / "meta.json").read_text()),
        "fairness": json.loads((MODEL_DIR / "fairness.json").read_text()),
        "_explainers": {},
    }


def predict(bundle: dict, profiles) -> tuple[np.ndarray, np.ndarray]:
    """Return (P(placed), P(product-tier)) as arrays. Product-tier can't exceed placed."""
    X = to_frame(profiles)
    p_placed = bundle["placed"].predict_proba(X)[:, 1]
    p_product = bundle["product"].predict_proba(X)[:, 1]
    return p_placed, np.minimum(p_product, p_placed)


def predict_one(bundle: dict, profile: dict) -> tuple[float, float]:
    a, b = predict(bundle, profile)
    return float(a[0]), float(b[0])


# --------------------------------------------------------------------------- #
# Explanations
# --------------------------------------------------------------------------- #
def _shap_values(bundle: dict, target: str, X: pd.DataFrame):
    """SHAP values (log-odds) if the shap package and a tree model are available, else None."""
    try:
        import shap  # noqa: WARNING - optional dependency
    except ImportError:
        return None
    try:
        cache = bundle["_explainers"]
        if target not in cache:
            cache[target] = shap.TreeExplainer(bundle[target])
        sv = cache[target].shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        return np.asarray(sv)[0]
    except Exception:
        return None


def explain(bundle: dict, profile: dict, target: str = "placed") -> pd.DataFrame:
    """Per-feature impact for one student.

    impact_pp  : percentage-point change in probability vs. a *typical* student on that
                 feature alone (everything else held at this student's values).
    shap       : SHAP value in log-odds (only when the `shap` package is installed).
    """
    model = bundle[target]
    typical = bundle["meta"]["typical"]
    X = to_frame(profile)
    p_full = float(model.predict_proba(X)[0, 1])

    rows = []
    for f in FEATURES:
        Xb = X.copy()
        Xb[f] = typical[f]
        p_base = float(model.predict_proba(Xb)[0, 1])
        rows.append(
            {
                "feature": f,
                "label": LABELS[f],
                "value": display_value(f, X[f].iloc[0]),
                "impact_pp": (p_full - p_base) * 100,
            }
        )
    df = pd.DataFrame(rows)

    sv = _shap_values(bundle, target, X)
    if sv is not None:
        df["shap"] = sv
    return df.sort_values("impact_pp", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


LEVERS = [
    ("projects", 1, "+1 project"),
    ("internships", 1, "+1 internship"),
    ("coding_hours", 5, "+5 coding hrs/week"),
    ("communication", 1, "+1 communication point"),
    ("hackathons", 1, "+1 hackathon"),
    ("certifications", 1, "+1 certification"),
]


def apply_changes(profile: dict, changes: dict) -> dict:
    new = dict(profile)
    for f, delta in changes.items():
        new[f] = new[f] + delta
    return clean_profile(new)


def lever_table(bundle: dict, profile: dict) -> pd.DataFrame:
    """Gain (in percentage points) from one small improvement at a time."""
    p0, q0 = predict_one(bundle, profile)
    rows = []
    for f, delta, label in LEVERS:
        p1, q1 = predict_one(bundle, apply_changes(profile, {f: delta}))
        rows.append(
            {
                "Improvement": label,
                "Placement odds (pts)": (p1 - p0) * 100,
                "Product-company odds (pts)": (q1 - q0) * 100,
            }
        )
    return pd.DataFrame(rows).sort_values("Placement odds (pts)", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Response storage (SQLite, WAL mode so many writers + a reader coexist)
# --------------------------------------------------------------------------- #
_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    cgpa REAL, projects INTEGER, internships INTEGER, coding_hours REAL,
    communication INTEGER, certifications INTEGER, hackathons INTEGER,
    branch_code INTEGER, p_placed REAL, p_product REAL
)
"""


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(_SCHEMA)
    return conn


def add_response(profile: dict, p_placed: float, p_product: float) -> None:
    """Store one anonymous response. No names, emails or IDs are ever collected."""
    with closing(_conn()) as conn, conn:
        conn.execute(
            "INSERT INTO responses (ts, cgpa, projects, internships, coding_hours, communication,"
            " certifications, hackathons, branch_code, p_placed, p_product)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                time.time(),
                profile["cgpa"],
                profile["projects"],
                profile["internships"],
                profile["coding_hours"],
                profile["communication"],
                profile["certifications"],
                profile["hackathons"],
                profile["branch_code"],
                p_placed,
                p_product,
            ),
        )


def read_responses() -> pd.DataFrame:
    with closing(_conn()) as conn:
        df = pd.read_sql_query("SELECT * FROM responses ORDER BY id", conn)
    if len(df):
        df["branch"] = df["branch_code"].map(lambda i: BRANCHES[int(i)])
    return df


def count_responses() -> int:
    with closing(_conn()) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0])


def clear_responses() -> None:
    with closing(_conn()) as conn, conn:
        conn.execute("DELETE FROM responses")
