"""Phase 1/2: train the LightGBM ranker on the features the Go consumer code produced.

Input: data/processed/features.csv from go/cmd/featurereplay - one row per impression with
the label (the one Go label rule) and the ranker's feature vector exactly as serving builds
it (go/internal/ranking.Vector), as of the impression time. No feature is computed here.

Train on standard/train, early-stop on standard/valid (AUC), report AUC and log loss on
standard/test and random/test - the random-exposure test is the fairer one. The exported
model is the smallest within AUC_TOLERANCE of the best valid AUC (or --trees N); the AUC-vs-size
curve goes to results/phase2_ranker_curve.csv, the serving cost per size comes from
go/cmd/benchranker. Single-feature
AUCs are reported alongside for context. Never trains on the random log.

Writes artifacts/ranker/{model.json, model.txt, meta.json, parity.json}. export_artifacts.py
copies the JSON dump into artifacts/serving for Go; model.txt is kept for inspection only and results/phase2_ranker*.csv.

Run from python/:  uv run python scripts/train_ranker.py
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from recsys.config import ARTIFACTS_DIR, PROCESSED_DIR, RESULTS_DIR

ID_COLUMNS = ["request_id", "user_id", "item_id", "ts", "log", "split", "label"]
PARAMS = {
    "objective": "binary",
    "metric": "auc",  # the only metric, so early stopping selects by AUC
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 0,
    "verbose": -1,
}
SINGLE_FEATURES = ["item_long_view_rate_24h", "long_view_rate_1h", "tag_affinity", "item_views_24h", "duration_s"]
OUT_DIR = ARTIFACTS_DIR / "ranker"
N_PARITY = 25
N_BENCH = 2000
TREE_GRID = [10, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400]
# Export the smallest model within this valid AUC of the best: about the AUC's sampling noise
# on standard/valid (~122k rows), so larger models buy no gain we can measure.
AUC_TOLERANCE = 0.001


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, help="export exactly this many trees instead of the tolerance rule")
    args = ap.parse_args()
    df = pd.read_csv(PROCESSED_DIR / "features.csv")
    features = [c for c in df.columns if c not in ID_COLUMNS]
    part = {
        (log, split): df[(df["log"] == log) & (df["split"] == split)]
        for log in ("standard", "random") for split in ("train", "valid", "test")
    }
    train, valid = part[("standard", "train")], part[("standard", "valid")]
    print(f"{len(features)} features; train {len(train):,} rows ({train['label'].mean():.3f} positive), "
          f"valid {len(valid):,}")

    booster = lgb.train(
        PARAMS,
        lgb.Dataset(train[features], train["label"], feature_name=features),
        num_boost_round=2000,
        valid_sets=[lgb.Dataset(valid[features], valid["label"], feature_name=features)],
        callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False), lgb.log_evaluation(100)],
    )
    best = booster.best_iteration
    print(f"best iteration {best} (valid AUC {booster.best_score['valid_0']['auc']:.4f})")

    # Accuracy vs size: AUC at a grid of tree counts. Selection uses standard/valid only.
    grid = sorted({n for n in TREE_GRID if n < best} | {best})
    curve = []
    for n in grid:
        for (log, split), d in part.items():
            if split != "train" and len(d):
                curve.append({"n_trees": n, "log": log, "split": split,
                              "auc": roc_auc_score(d["label"], booster.predict(d[features], num_iteration=n))})
    curve = pd.DataFrame(curve)
    sel = curve[(curve["log"] == "standard") & (curve["split"] == "valid")].set_index("n_trees")["auc"]
    if args.trees:
        chosen = args.trees
        rule = f"--trees {chosen}"
    else:
        chosen = int(sel[sel >= sel.max() - AUC_TOLERANCE].index.min())
        rule = f"smallest grid size within {AUC_TOLERANCE} of the best standard/valid AUC ({sel.max():.4f})"
    print(f"chosen {chosen} trees: {rule}")

    rows = []
    for (log, split), d in part.items():
        if len(d) == 0:
            continue
        for name, n in (("lightgbm", chosen), ("lightgbm_best", best)):
            p = booster.predict(d[features], num_iteration=n)
            rows.append({"model": name, "n_trees": n, "log": log, "split": split, "auc": roc_auc_score(d["label"], p),
                         "logloss": log_loss(d["label"], p), "n": len(d), "positive_rate": d["label"].mean()})
        for f in SINGLE_FEATURES:
            rows.append({"model": f"single:{f}", "n_trees": 0, "log": log, "split": split,
                         "auc": roc_auc_score(d["label"], d[f]), "logloss": np.nan, "n": len(d),
                         "positive_rate": d["label"].mean()})
    results = pd.DataFrame(rows).round(4)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / "phase2_ranker.csv", index=False)
    curve.round(5).to_csv(RESULTS_DIR / "phase2_ranker_curve.csv", index=False)
    importance = pd.DataFrame({"feature": features,
                               "gain": booster.feature_importance("gain", iteration=chosen),
                               "splits": booster.feature_importance("split", iteration=chosen)})
    importance["gain_share"] = (importance["gain"] / importance["gain"].sum()).round(4)
    importance.sort_values("gain", ascending=False).to_csv(RESULTS_DIR / "phase2_ranker_importance.csv", index=False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(OUT_DIR / "model.txt"), num_iteration=chosen)
    (OUT_DIR / "model.json").write_text(json.dumps(booster.dump_model(num_iteration=chosen)))
    # The full model and real feature vectors, for go/cmd/benchranker's cost-vs-size curve.
    (OUT_DIR / "model_full.json").write_text(json.dumps(booster.dump_model(num_iteration=best)))
    sample = part[("standard", "test")].sample(N_BENCH, random_state=1)
    (OUT_DIR / "sample_vectors.json").write_text(json.dumps(sample[features].to_numpy().tolist()))
    test = part[("standard", "test")].sample(N_PARITY, random_state=0)
    probs = booster.predict(test[features], num_iteration=chosen)
    (OUT_DIR / "parity.json").write_text(json.dumps(
        [{"x": [float(v) for v in x], "p": float(p)} for x, p in zip(test[features].to_numpy(), probs)]))
    test_auc = {f"{r['log']}_{r['split']}": r["auc"] for r in rows if r["model"] == "lightgbm"}
    (OUT_DIR / "meta.json").write_text(json.dumps({
        "feature_names": features, "n_trees": chosen, "n_trees_best": best, "selection": rule,
        "params": PARAMS, "auc": test_auc, "trained_on": "standard/train, early-stopped on standard/valid AUC",
    }, indent=2))

    view = results[results["split"].isin(["valid", "test"])]
    print(view.pivot_table(index="model", columns=["log", "split"], values="auc").round(4).to_string())
    print(f"wrote {OUT_DIR} and results/phase2_ranker*.csv")


if __name__ == "__main__":
    main()
