"""Train the placement models, evaluate them, and run a fairness audit.

Usage:
    python train.py                      # uses data/placement.csv if present, else synthetic data
    python train.py --data my_data.csv   # use a specific real dataset

Outputs (in models/): placed.joblib, product.joblib, meta.json, fairness.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import BRANCHES, DATA_DIR, FEATURES, LABELS, MODEL_DIR
from generate_data import generate

SEED = 42
TARGETS = {"placed": "placed", "product": "product_tier"}


def load_data(path: str | None, n: int) -> tuple[pd.DataFrame, str]:
    csv = Path(path) if path else DATA_DIR / "placement.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        if "branch_code" not in df.columns:
            lookup = {b: i for i, b in enumerate(BRANCHES)}
            unknown = set(df["branch"]) - set(lookup)
            if unknown:
                raise ValueError(f"Unknown branch values {unknown}; allowed: {BRANCHES}")
            df["branch_code"] = df["branch"].map(lookup)
        missing = [c for c in FEATURES + list(TARGETS.values()) if c not in df.columns]
        if missing:
            raise ValueError(f"{csv} is missing columns: {missing}")
        return df, "real"
    return generate(n, SEED), "synthetic"


# Domain knowledge baked into the model: more CGPA / projects / internships / practice /
# communication / certifications / hackathons should never LOWER predicted odds. Without this,
# tree models can wiggle in sparse regions and the what-if simulator might tell a student that
# "+1 project" hurts them. Branch is categorical, so it is left unconstrained.
MONOTONIC = [0 if f == "branch_code" else 1 for f in FEATURES]


def make_gbm():
    """XGBoost if installed, otherwise scikit-learn HistGradientBoosting (both monotonic)."""
    try:
        from xgboost import XGBClassifier

        return (
            XGBClassifier(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                monotone_constraints="(" + ",".join(map(str, MONOTONIC)) + ")",
                eval_metric="logloss",
                random_state=SEED,
            ),
            "XGBoost (monotonic)",
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        return (
            HistGradientBoostingClassifier(
                max_iter=250,
                max_depth=3,
                learning_rate=0.06,
                monotonic_cst=MONOTONIC,
                early_stopping=False,
                random_state=SEED,
            ),
            "scikit-learn HistGradientBoosting (monotonic; xgboost not installed)",
        )


def make_baseline():
    pre = ColumnTransformer(
        [
            ("branch", OneHotEncoder(handle_unknown="ignore"), ["branch_code"]),
            ("num", StandardScaler(), [f for f in FEATURES if f != "branch_code"]),
        ]
    )
    return make_pipeline(pre, LogisticRegression(max_iter=1000))


def feature_importance(model, X_test, y_test) -> dict:
    """Mean |SHAP| if available, otherwise permutation importance. Returned as % share."""
    try:
        import shap

        sample = X_test.sample(min(1000, len(X_test)), random_state=SEED)
        sv = shap.TreeExplainer(model).shap_values(sample)
        sv = sv[1] if isinstance(sv, list) else sv
        raw = np.abs(np.asarray(sv)).mean(axis=0)
        method = "mean |SHAP|"
    except Exception:
        res = permutation_importance(
            model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1
        )
        raw = np.clip(res.importances_mean, 0, None)
        method = "permutation importance (AUC drop)"
    share = raw / raw.sum() * 100 if raw.sum() > 0 else raw
    return {
        "method": method,
        "values": {f: float(s) for f, s in sorted(zip(FEATURES, share), key=lambda t: -t[1])},
    }


def fairness_audit(df_test: pd.DataFrame, p: np.ndarray, y: np.ndarray) -> dict:
    """Compare predictions across groups that are NOT given to the model as inputs."""
    report = {}
    for col in ("gender", "college_tier"):
        if col not in df_test.columns:
            continue
        rows = []
        for g, idx in df_test.groupby(col).groups.items():
            pos = df_test.index.get_indexer(idx)
            pg, yg = p[pos], y[pos]
            rows.append(
                {
                    "group": str(g),
                    "n": int(len(pos)),
                    "actual_rate": float(yg.mean()),
                    "avg_predicted": float(pg.mean()),
                    "selection_rate": float((pg >= 0.5).mean()),
                    "tpr": float((pg[yg == 1] >= 0.5).mean()) if (yg == 1).any() else None,
                    "auc": float(roc_auc_score(yg, pg)) if 0 < yg.sum() < len(yg) else None,
                }
            )
        sel = [r["selection_rate"] for r in rows]
        tpr = [r["tpr"] for r in rows if r["tpr"] is not None]
        di = min(sel) / max(sel) if max(sel) > 0 else None
        report[col] = {
            "groups": rows,
            "disparate_impact_ratio": di,
            "tpr_gap": float(max(tpr) - min(tpr)) if tpr else None,
            # Four-fifths rule of thumb: a ratio below 0.8 deserves a closer look.
            "flag": bool(di is not None and di < 0.8),
        }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="path to a real placement CSV")
    ap.add_argument("--n", type=int, default=6000, help="rows of synthetic data if no CSV")
    args = ap.parse_args()

    df, source = load_data(args.data, args.n)
    print(f"Data source: {source} | rows: {len(df)}")

    MODEL_DIR.mkdir(exist_ok=True)
    train_idx, test_idx = train_test_split(
        df.index, test_size=0.25, random_state=SEED, stratify=df["placed"]
    )
    X_train, X_test = df.loc[train_idx, FEATURES], df.loc[test_idx, FEATURES]
    df_test = df.loc[test_idx].reset_index(drop=True)

    metrics, models, p_test = {}, {}, {}
    model_name = None
    for key, target in TARGETS.items():
        y_train, y_test = df.loc[train_idx, target], df.loc[test_idx, target]
        gbm, model_name = make_gbm()
        gbm.fit(X_train, y_train)
        base = make_baseline().fit(X_train, y_train)
        p_gbm = gbm.predict_proba(X_test)[:, 1]
        p_base = base.predict_proba(X_test)[:, 1]
        metrics[key] = {
            "auc_gbm": float(roc_auc_score(y_test, p_gbm)),
            "auc_logreg_baseline": float(roc_auc_score(y_test, p_base)),
            "brier_gbm": float(brier_score_loss(y_test, p_gbm)),
            "base_rate": float(df[target].mean()),
        }
        models[key] = gbm
        p_test[key] = (p_gbm, y_test.to_numpy())
        joblib.dump(gbm, MODEL_DIR / f"{key}.joblib")
        print(
            f"[{key:7s}] AUC {metrics[key]['auc_gbm']:.3f} (logreg baseline "
            f"{metrics[key]['auc_logreg_baseline']:.3f}) | Brier {metrics[key]['brier_gbm']:.3f}"
        )

    importance = feature_importance(models["placed"], X_test, p_test["placed"][1])

    typical = {f: float(df[f].median()) for f in FEATURES}
    typical["branch_code"] = int(df["branch_code"].mode().iloc[0])

    meta = {
        "data_source": source,
        "n_rows": int(len(df)),
        "model_name": model_name,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES,
        "labels": LABELS,
        "typical": typical,
        "metrics": metrics,
        "importance": importance,
    }
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=2))

    fairness = fairness_audit(df_test, *p_test["placed"])
    (MODEL_DIR / "fairness.json").write_text(json.dumps(fairness, indent=2))

    print("\nTop features (" + importance["method"] + "):")
    for f, s in list(importance["values"].items())[:5]:
        print(f"  {LABELS[f]:32s} {s:5.1f}%")
    print("\nFairness audit (placement model):")
    for col, rep in fairness.items():
        di = rep["disparate_impact_ratio"]
        print(f"  {col}: disparate-impact ratio {di:.2f}, TPR gap {rep['tpr_gap']:.3f}, "
              f"{'REVIEW' if rep['flag'] else 'ok'}")
    print(f"\nSaved models to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
