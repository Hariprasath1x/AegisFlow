"""AegisFlow M3 Stage 3.4.2 (Track A): Chunked Dev Loader & Controlled Ablation Runner.

Hardens the data-access boundary by reading only minimal Track A raw columns
in bounded chunks and filtering to permitted development TransactionIDs before
DataFrame materialization. Reuses run_dev_ablation() against MLflow experiment
`aegisflow-m3-stage-3-4-2-production-features`. Never accesses X_test.
"""
from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import pandas as pd

from ..features.stage_3_4_1_features import (
    compute_amount_cents,
    compute_email_p_r_match,
    compute_strictly_prior_entity_stats,
    fit_frequency_encoders,
    apply_frequency_encoders,
)
from ..features.stage_3_4_2_features import compute_stage_3_4_2_behavioral_features
from .matrix import build, encode_categoricals
from .splits import strict_maturity_mask, time_split, training_cutoff
from .stage_3_3_experiments import split_calibration_and_threshold
from .stage_3_4_1_experiments import ISOLATED_MLFLOW_URI, run_dev_ablation

EXPERIMENT_NAME_3_4_2 = "aegisflow-m3-stage-3-4-2-production-features"
ARTIFACTS_ROOT_3_4_2 = pathlib.Path("artifacts/fraud/stage_3_4_2")

# Minimal Track A raw columns only (zero Vesta C/D/V/M/card2/card3 columns read)
RAW_TX_COLS_TRACK_A = ["TransactionID", "P_emaildomain", "R_emaildomain"]
RAW_ID_COLS_TRACK_A = ["TransactionID", "DeviceInfo"]


def load_chunked_filtered_raw_track_a(
    raw_dir: str | pathlib.Path,
    allowed_tids: set[str],
    chunksize: int = 50_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read raw Track A CSV columns in bounded chunks, retaining only allowed_tids."""
    raw_path = pathlib.Path(raw_dir)

    tx_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        raw_path / "train_transaction.csv",
        usecols=RAW_TX_COLS_TRACK_A,
        chunksize=chunksize,
    ):
        tids = chunk["TransactionID"].astype(str)
        filtered = chunk[tids.isin(allowed_tids)].copy()
        if not filtered.empty:
            filtered["_tid_str"] = tids.loc[filtered.index]
            tx_chunks.append(filtered.drop(columns=["TransactionID"]))
    tx_filtered = (
        pd.concat(tx_chunks, ignore_index=True)
        if tx_chunks
        else pd.DataFrame(columns=["P_emaildomain", "R_emaildomain", "_tid_str"])
    )
    if tx_filtered["_tid_str"].duplicated().any():
        raise ValueError("Duplicate TransactionID in filtered train_transaction.csv")

    id_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        raw_path / "train_identity.csv",
        usecols=RAW_ID_COLS_TRACK_A,
        chunksize=chunksize,
    ):
        tids = chunk["TransactionID"].astype(str)
        filtered = chunk[tids.isin(allowed_tids)].copy()
        if not filtered.empty:
            filtered["_tid_str"] = tids.loc[filtered.index]
            filtered["has_identity_record"] = 1
            id_chunks.append(filtered.drop(columns=["TransactionID"]))
    id_filtered = (
        pd.concat(id_chunks, ignore_index=True)
        if id_chunks
        else pd.DataFrame(columns=["DeviceInfo", "_tid_str", "has_identity_record"])
    )
    if id_filtered["_tid_str"].duplicated().any():
        raise ValueError("Duplicate TransactionID in filtered train_identity.csv")

    return tx_filtered, id_filtered


def prepare_dev_only_track_a(
    params: dict[str, Any],
    parquet_path: str | pathlib.Path = "data/processed/ieee_transactions.parquet",
    raw_dir: str | pathlib.Path = "data/raw/ieee",
    chunksize: int = 50_000,
) -> dict[str, Any]:
    """Prepare mature development partitions ONLY for Stage 3.4.2 Track A."""
    df = pd.read_parquet(parquet_path)
    if not df["ts"].is_monotonic_increasing:
        df = df.sort_values("ts").reset_index(drop=True)

    df["split"] = time_split(
        df["ts"],
        params["train_weeks"],
        params["test_weeks"],
        params["embargo_hours"],
    )
    training_as_of = training_cutoff(
        df["ts"],
        params["train_weeks"],
        params["embargo_hours"],
    )
    mature_mask = strict_maturity_mask(
        df["ts"],
        as_of=training_as_of,
        horizon_days=params["label_horizon_days"],
    )

    train_df = (
        df[(df["split"] == "train") & mature_mask]
        .sort_values("ts")
        .reset_index(drop=True)
    )
    if len(train_df) == 0:
        raise ValueError("Mature training split is empty")

    train_df["_tid_str"] = train_df["transaction_id"].astype(str)
    allowed_tids = set(train_df["_tid_str"])

    tx_filtered, id_filtered = load_chunked_filtered_raw_track_a(
        raw_dir, allowed_tids=allowed_tids, chunksize=chunksize
    )
    if not set(tx_filtered["_tid_str"]).issubset(allowed_tids):
        raise AssertionError("Held-out rows leaked into tx_filtered")
    if not set(id_filtered["_tid_str"]).issubset(allowed_tids):
        raise AssertionError("Held-out rows leaked into id_filtered")

    n_before = len(train_df)
    merged = train_df.merge(tx_filtered, on="_tid_str", how="left").merge(
        id_filtered, on="_tid_str", how="left"
    )
    if len(merged) != n_before:
        raise AssertionError(f"Join altered row count: {n_before} -> {len(merged)}")
    if not merged["transaction_id"].is_unique:
        raise AssertionError("Duplicate transaction_id after join")
    merged["has_identity_record"] = merged["has_identity_record"].fillna(0).astype(int)

    n_train = len(merged)
    cut_val = int(n_train * (1.0 - params["val_fraction"] - params["calibration_fraction"]))
    cut_cal = int(n_train * (1.0 - params["calibration_fraction"]))

    _, base_mapping = encode_categoricals(merged.iloc[:cut_val])
    entity_col = params.get("entity_column", "benchmark_entity_id")

    X_base, _ = build(
        merged,
        mapping=base_mapping,
        entity_column=entity_col,
        active_only=True,
    )

    # A4 features (strictly X_fit encoder for DeviceInfo)
    enc_341 = fit_frequency_encoders(merged.iloc[:cut_val], ["DeviceInfo"])
    freq_341 = apply_frequency_encoders(merged, enc_341, {"DeviceInfo": "cat__device_info_freq"})
    prior_341 = compute_strictly_prior_entity_stats(merged, entity_col=entity_col)

    X_a4_extra = pd.DataFrame(
        {
            "has_identity_record": merged["has_identity_record"].astype(float).to_numpy(),
            "prior_txn_count": prior_341["prior_txn_count"].to_numpy(),
            "amount_to_prior_mean_ratio": prior_341["amount_to_prior_mean_ratio"].to_numpy(),
            "amount_cents": compute_amount_cents(merged["amount"]),
            "email_P_R_match": compute_email_p_r_match(
                merged["P_emaildomain"], merged["R_emaildomain"]
            ),
            "cat__device_info_freq": freq_341["cat__device_info_freq"].to_numpy(),
        },
        index=merged.index,
    )

    X_342_extra = compute_stage_3_4_2_behavioral_features(merged, entity_col=entity_col)

    X_all = pd.concat([X_base, X_a4_extra, X_342_extra], axis=1)
    y_all = merged["is_fraud"].to_numpy()

    X_cal_full = X_all.iloc[cut_cal:]
    y_cal_full = y_all[cut_cal:]
    cal_split = split_calibration_and_threshold(X_cal_full, y_cal_full, 2.0 / 3.0)

    return {
        "X_fit": X_all.iloc[:cut_val],
        "y_fit": y_all[:cut_val],
        "X_val": X_all.iloc[cut_val:cut_cal],
        "y_val": y_all[cut_val:cut_cal],
        "X_cal_fit": cal_split["X_cal_fit"],
        "y_cal_fit": cal_split["y_cal_fit"],
        "X_thresh": cal_split["X_thresh"],
        "y_thresh": cal_split["y_thresh"],
    }


def run_stage_3_4_2_experiment(
    exp_id: str,
    feature_set_name: str,
    feature_cols: list[str],
    dev_data: dict[str, Any],
    model_family: str,
    model_params: dict[str, Any],
    tracking_uri: str = ISOLATED_MLFLOW_URI,
    experiment_name: str = EXPERIMENT_NAME_3_4_2,
    artifacts_root: pathlib.Path = ARTIFACTS_ROOT_3_4_2,
) -> dict[str, Any]:
    """Run one Stage 3.4.2 Track A experiment using development partitions only."""
    return run_dev_ablation(
        exp_id=exp_id,
        feature_set_name=feature_set_name,
        feature_cols=feature_cols,
        dev_data=dev_data,
        model_family=model_family,
        model_params=model_params,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        artifacts_root=artifacts_root,
    )
