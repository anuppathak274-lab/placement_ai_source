"""Rehearsal tool: pour fake audience responses into the live dashboard.

    python simulate_audience.py --n 300 --seconds 60     # trickle in 300 responses over a minute
    python simulate_audience.py --clear                  # wipe the board before the real talk
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import common as C
from generate_data import generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seconds", type=float, default=30, help="spread arrivals over this long")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--clear", action="store_true", help="delete all stored responses and exit")
    args = ap.parse_args()

    if args.clear:
        C.clear_responses()
        print("Cleared all responses.")
        return

    bundle = C.load_bundle()
    pool = generate(args.n, args.seed)
    rng = np.random.default_rng(args.seed)
    gaps = rng.exponential(args.seconds / args.n, args.n)

    for i, (_, row) in enumerate(pool.iterrows(), 1):
        profile = C.clean_profile({f: row[f] for f in C.FEATURES})
        p, q = C.predict_one(bundle, profile)
        C.add_response(profile, p, q)
        if i % 25 == 0 or i == args.n:
            print(f"  {i}/{args.n} sent (board total: {C.count_responses()})")
        time.sleep(gaps[i - 1])


if __name__ == "__main__":
    main()
