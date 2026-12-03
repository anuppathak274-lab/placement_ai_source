"""Synthetic campus-placement dataset.

IMPORTANT: this data is SIMULATED. Relationships (more internships -> better odds, etc.)
are hand-specified to look like typical campus trends. It exists so the project runs
end-to-end out of the box. For a real talk, drop a real CSV at data/placement.csv
(see README for the schema) and re-run `python train.py`.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import BRANCHES, DATA_DIR


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def generate(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    branch_code = rng.choice(len(BRANCHES), n, p=[0.34, 0.18, 0.18, 0.10, 0.12, 0.08])
    ability = rng.normal(0, 1, n)  # latent trait that makes features correlate

    cgpa = np.clip(7.5 + 0.7 * ability + rng.normal(0, 0.45, n), 5, 10).round(2)
    projects = np.clip(rng.poisson(np.exp(0.7 + 0.25 * ability)), 0, 10)
    internships = np.clip(rng.poisson(np.exp(-0.4 + 0.35 * ability)), 0, 5)
    coding_hours = np.clip(rng.gamma(2.0, 3.0, n) * np.exp(0.2 * ability), 0, 40).round(0)
    communication = np.clip(np.round(6 + 0.8 * ability + rng.normal(0, 1.4, n)), 1, 10)
    certifications = np.clip(rng.poisson(np.exp(0.2 + 0.2 * ability)), 0, 8)
    hackathons = np.clip(rng.poisson(np.exp(-0.5 + 0.3 * ability)), 0, 8)

    branch_bonus = np.array([0.5, 0.4, 0.0, -0.2, -0.5, -0.7])[branch_code]

    z_placed = (
        -1.3
        + 1.1 * (cgpa - 7.0)
        + 0.30 * projects
        + 0.70 * internships
        + 0.05 * coding_hours
        + 0.22 * (communication - 6)
        + 0.12 * certifications
        + 0.10 * hackathons
        + branch_bonus
        + rng.normal(0, 0.6, n)
    )
    placed = rng.random(n) < _sigmoid(z_placed)

    is_tech = np.isin(branch_code, [0, 1]).astype(float)
    z_product = (
        -4.6
        + 0.9 * (cgpa - 7.0)
        + 0.25 * projects
        + 0.60 * internships
        + 0.10 * coding_hours
        + 0.10 * (communication - 6)
        + 0.15 * hackathons
        + 0.6 * is_tech
        + rng.normal(0, 0.6, n)
    )
    product_tier = placed & (rng.random(n) < _sigmoid(z_product))

    # Demographic columns exist ONLY so the fairness audit has something to check.
    # They are NOT model inputs, and here they are independent of outcomes by construction.
    gender = rng.choice(["Female", "Male"], n, p=[0.42, 0.58])
    college_tier = rng.choice([1, 2, 3], n, p=[0.2, 0.45, 0.35])

    return pd.DataFrame(
        {
            "cgpa": cgpa,
            "projects": projects,
            "internships": internships,
            "coding_hours": coding_hours,
            "communication": communication.astype(int),
            "certifications": certifications,
            "hackathons": hackathons,
            "branch": [BRANCHES[i] for i in branch_code],
            "branch_code": branch_code,
            "gender": gender,
            "college_tier": college_tier,
            "placed": placed.astype(int),
            "product_tier": product_tier.astype(int),
        }
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    DATA_DIR.mkdir(exist_ok=True)
    df = generate(args.n, args.seed)
    out = DATA_DIR / "synthetic.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows -> {out}")
    print(f"Placed rate: {df.placed.mean():.1%} | Product-tier rate: {df.product_tier.mean():.1%}")
