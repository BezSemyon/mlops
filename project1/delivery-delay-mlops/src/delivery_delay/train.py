"""Chronological baseline, CatBoost/Optuna experiments, and one-time test evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import catboost
import mlflow
import numpy as np
import optuna
import polars as pl
from catboost import CatBoostClassifier, Pool

from delivery_delay import __version__
from delivery_delay.features import CAT_FEATURES, FEATURES
from delivery_delay.metrics import baseline_score, best_f1_threshold, compute_metrics


def split_chronological(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    sorted_df = df.sort("purchase_dt", "order_id")
    n = sorted_df.height
    if n < 30:
        raise ValueError("Need at least 30 orders for temporal train/validation/test splitting")
    train_end = int(0.70 * n)
    val_end = int(0.85 * n)
    return (
        sorted_df.slice(0, train_end),
        sorted_df.slice(train_end, val_end - train_end),
        sorted_df.slice(val_end),
    )


def make_pool(frame: pl.DataFrame) -> Pool:
    return Pool(
        data=frame.select(FEATURES),
        label=frame["target"].to_numpy(),
        cat_features=CAT_FEATURES,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def build_model(params: dict, seed: int, threads: int) -> CatBoostClassifier:
    return CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="PRAUC:type=Classic",
        iterations=1200,
        random_seed=seed,
        thread_count=threads,
        bootstrap_type="Bernoulli",
        allow_writing_files=False,
        verbose=False,
        **params,
    )


def train(
    dataset: Path,
    geo_lookup: Path,
    bundle_dir: Path,
    n_trials: int,
    seed: int,
    threads: int,
    study_db: Path,
    seller_history: Path = Path("data/processed/seller_history.parquet"),
) -> None:
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if not dataset.is_file() or not geo_lookup.is_file():
        raise FileNotFoundError("First run delivery-prepare to build parquet and geo lookup files")
    if not seller_history.is_file():
        raise FileNotFoundError("First run delivery-prepare to build seller_history.parquet")
    np.random.seed(seed)
    df = pl.scan_parquet(dataset).collect()
    if df["order_id"].n_unique() != df.height:
        raise ValueError("Duplicate order_id: the dataset must contain exactly one row/order")
    train_df, val_df, test_df = split_chronological(df)
    for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        if part["target"].n_unique() != 2:
            raise ValueError(f"{name} split lacks positive or negative examples")
    train_pool, val_pool = make_pool(train_df), make_pool(val_df)
    y_val = val_df["target"].to_numpy()
    y_test = test_df["target"].to_numpy()

    fingerprint = sha256_file(dataset)
    # Old Optuna trials cannot silently carry over to a new dataset or seed.
    study_name = f"delay_{fingerprint[:12]}_s{seed}"
    study_db.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{study_db.resolve().as_posix()}"
    study = optuna.create_study(
        direction="maximize", study_name=study_name, storage=storage,
        load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=seed),
    )
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("olist-delivery-delay")

    with mlflow.start_run(run_name="delivery-delay-experiment") as parent:
        mlflow.log_params({
            "seed": seed, "dataset_sha256": fingerprint, "n_trials_requested": n_trials,
            "train_n": train_df.height, "validation_n": val_df.height,
            "test_n": test_df.height, "split": "chronological_70_15_15",
            "target": "delivered_date_gt_estimated_date", "model": "CatBoostClassifier",
            "catboost_version": catboost.__version__, "polars_version": pl.__version__,
            "pipeline_version": __version__, "geo_sha256": sha256_file(geo_lookup),
            "seller_history_sha256": sha256_file(seller_history),
        })
        commit = git_commit()
        if commit:
            mlflow.set_tag("git.commit", commit)
        mlflow.set_tag("prediction_time", "checkout")
        mlflow.set_tag("selection_bias", "only delivered orders are labeled")

        base_val_prob = baseline_score(val_df)
        base_threshold = best_f1_threshold(y_val, base_val_prob)
        with mlflow.start_run(run_name="rule-based-baseline-validation", nested=True):
            mlflow.log_metrics({
                f"val_{k}": v for k, v in compute_metrics(y_val, base_val_prob, base_threshold).items()
            })
            mlflow.log_param("baseline_formula", "sigmoid(-2.6+0.00035*d+0.9*m-0.06*w)")

        def objective(trial: optuna.trial.Trial) -> float:
            params = {
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            }
            with mlflow.start_run(run_name=f"optuna-trial-{trial.number}", nested=True):
                mlflow.log_params({**params, "trial_number": trial.number})
                model = build_model(params, seed, threads)
                model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=70, use_best_model=True)
                probability = model.predict_proba(val_pool)[:, 1]
                score = compute_metrics(y_val, probability, threshold=0.5)
                mlflow.log_metrics({f"val_{k}": v for k, v in score.items()})
                mlflow.log_metric("best_iteration", model.best_iteration_)
                trial.set_user_attr("best_iteration", model.best_iteration_)
                return float(score["pr_auc"])

        study.optimize(objective, n_trials=n_trials, gc_after_trial=True)
        mlflow.log_params({f"best_{key}": value for key, value in study.best_params.items()})
        mlflow.log_metric("best_val_pr_auc_from_search", study.best_value)

        # Fresh best-parameter fit uses train + validation for early stopping, but
        # never uses the test set. Final model is NOT refit on train+val: threshold
        # and early stopping were tuned on the held-out validation period.
        best_model = build_model(study.best_params, seed, threads)
        best_model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=70, use_best_model=True)
        val_prob = best_model.predict_proba(val_pool)[:, 1]
        threshold = best_f1_threshold(y_val, val_prob)
        # Unlock the chronological test only after all tuning/threshold decisions.
        test_prob = best_model.predict_proba(make_pool(test_df))[:, 1]
        base_test_prob = baseline_score(test_df)
        with mlflow.start_run(run_name="rule-based-baseline-test", nested=True):
            mlflow.log_metrics({
                f"test_{k}": v for k, v in
                compute_metrics(y_test, base_test_prob, base_threshold).items()
            })
        val_metrics = compute_metrics(y_val, val_prob, threshold)
        test_metrics = compute_metrics(y_test, test_prob, threshold)
        mlflow.log_metrics({f"final_val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"final_test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metric("final_best_iteration", best_model.best_iteration_)

        bundle_dir.mkdir(parents=True, exist_ok=True)
        model_file = bundle_dir / "model.cbm"
        best_model.save_model(str(model_file))
        shutil.copy2(geo_lookup, bundle_dir / "geo_lookup.parquet")
        shutil.copy2(seller_history, bundle_dir / "seller_history.parquet")
        metadata = {
            "schema_version": 2, "pipeline_version": __version__, "model_type": "CatBoostClassifier",
            "target": "delivery_date > estimated_delivery_date (calendar dates)",
            "prediction_time": "checkout", "threshold": threshold,
            "feature_names": FEATURES, "categorical_features": CAT_FEATURES,
            "dataset_sha256": fingerprint, "geo_sha256": sha256_file(geo_lookup),
            "seller_history_sha256": sha256_file(seller_history),
            "seed": seed, "best_params": study.best_params,
            "validation_metrics": val_metrics, "test_metrics": test_metrics,
            "experiment_run_id": parent.info.run_id,
            "temporal_ranges": {
                name: [str(part["purchase_dt"].min()), str(part["purchase_dt"].max())]
                for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]
            },
        }
        (bundle_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        importances = pl.DataFrame({
            "feature": FEATURES, "importance": best_model.get_feature_importance(),
        }).sort("importance", descending=True)
        importances.write_csv(bundle_dir / "feature_importance.csv")
        mlflow.log_artifacts(str(bundle_dir), artifact_path="deployment_bundle")
        print(json.dumps({
            "run_id": parent.info.run_id, "bundle": str(bundle_dir),
            "validation": val_metrics, "test": test_metrics,
            "goals_met": test_metrics["pr_auc"] >= 0.2 and test_metrics["roc_auc"] >= 0.75,
        }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/orders_features.parquet"))
    parser.add_argument("--geo", type=Path, default=Path("data/processed/geo_lookup.parquet"))
    parser.add_argument("--seller-history", type=Path, default=Path("data/processed/seller_history.parquet"))
    parser.add_argument("--bundle-dir", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--n-trials", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--study-db", type=Path, default=Path("artifacts/optuna.db"))
    args = parser.parse_args()
    train(args.dataset, args.geo, args.bundle_dir, args.n_trials, args.seed, args.threads, args.study_db, args.seller_history)


if __name__ == "__main__":
    main()
