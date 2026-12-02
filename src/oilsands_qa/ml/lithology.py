"""Random Forest lithology classifier validated via leak-free GroupKFold by UWI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupKFold

from oilsands_qa.config import LITHOLOGY_CLASSES, PipelineConfig
from oilsands_qa.ml.petrophysics import MODEL_FEATURES


@dataclass
class LithologyModelResult:
    """Trained Random Forest model, GroupKFold validation metrics, and predictions."""

    model: RandomForestClassifier
    predictions_df: pd.DataFrame
    cv_metrics: dict[str, Any]
    feature_importances: pd.DataFrame
    confusion_matrix_df: pd.DataFrame


def train_and_predict_lithology(
    curves_df: pd.DataFrame,
    core_lithology_df: pd.DataFrame,
    config: PipelineConfig | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    save_dir: Path | None = None,
) -> LithologyModelResult:
    """Train a Random Forest classifier using GroupKFold grouped by UWI and predict all wells.

    Grouping by UWI guarantees that adjacent depth rows from the same well are never split
    across train and validation folds.
    """
    cfg = config or PipelineConfig()

    # Align depth keys to 2 decimal places before joining core labels
    work_df = curves_df.copy()
    work_df["_depth_key"] = work_df["DEPT"].round(2)

    core_df = core_lithology_df.copy()
    core_df["_depth_key"] = core_df["depth_m"].round(2)
    core_df = core_df.rename(columns={"uwi": "UWI", "lithology": "true_lithology"})

    merged = work_df.merge(
        core_df[["UWI", "_depth_key", "true_lithology"]],
        on=["UWI", "_depth_key"],
        how="left",
    ).drop(columns=["_depth_key"])

    labeled = merged[merged["true_lithology"].notna()].copy()
    unique_wells = labeled["UWI"].unique()
    if len(unique_wells) < 2:
        raise ValueError(
            f"Need at least 2 cored/labeled wells for GroupKFold validation (found {len(unique_wells)})."
        )

    actual_splits = min(n_splits, len(unique_wells))
    gkf = GroupKFold(n_splits=actual_splits)

    X = labeled[list(MODEL_FEATURES)].to_numpy(dtype=float)
    y = labeled["true_lithology"].to_numpy(dtype=str)
    groups = labeled["UWI"].to_numpy(dtype=str)

    oof_preds = np.empty_like(y, dtype=object)
    fold_records: list[dict[str, Any]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups), start=1):
        train_uwis = set(groups[train_idx])
        val_uwis = set(groups[val_idx])
        # Strict assertion preventing well-level data leakage
        if not train_uwis.isdisjoint(val_uwis):
            raise RuntimeError("Data leakage detected: overlapping UWIs between train and val folds!")

        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=random_state + fold_idx,
            n_jobs=-1,
        )
        clf.fit(X[train_idx], y[train_idx])
        val_pred = clf.predict(X[val_idx])
        oof_preds[val_idx] = val_pred

        fold_records.append(
            {
                "fold": fold_idx,
                "train_wells": len(train_uwis),
                "val_wells": len(val_uwis),
                "val_samples": int(len(val_idx)),
                "accuracy": round(float(accuracy_score(y[val_idx], val_pred)), 4),
                "macro_f1": round(float(f1_score(y[val_idx], val_pred, average="macro")), 4),
                "weighted_f1": round(float(f1_score(y[val_idx], val_pred, average="weighted")), 4),
            }
        )

    present_labels = [lbl for lbl in LITHOLOGY_CLASSES if lbl in set(y)]
    overall_acc = round(float(accuracy_score(y, oof_preds)), 4)
    overall_macro_f1 = round(float(f1_score(y, oof_preds, average="macro")), 4)
    overall_weighted_f1 = round(float(f1_score(y, oof_preds, average="weighted")), 4)
    cls_report = classification_report(y, oof_preds, labels=present_labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, oof_preds, labels=present_labels)
    cm_df = pd.DataFrame(cm, index=present_labels, columns=present_labels)

    # Fit final production model on all cored wells
    final_model = RandomForestClassifier(
        n_estimators=250,
        max_depth=14,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    final_model.fit(X, y)

    # Predict lithology across ALL wells (cored + uncored)
    X_all = merged[list(MODEL_FEATURES)].to_numpy(dtype=float)
    proba_all = final_model.predict_proba(X_all)
    pred_idx = np.argmax(proba_all, axis=1)
    pred_classes = final_model.classes_[pred_idx]
    pred_conf = np.max(proba_all, axis=1)

    merged["predicted_lithology"] = pred_classes
    merged["pred_confidence"] = np.round(pred_conf, 4)

    # Flag petrophysical + lithology-verified net pay intervals
    merged["is_net_pay"] = (
        (merged["predicted_lithology"] == "Oil Sand")
        & (merged["VSH"] <= cfg.vsh_cutoff)
        & (merged["PHIE"] >= cfg.phie_cutoff)
        & (merged["RESD"] >= cfg.resd_pay_cutoff)
        & (merged["SW"] <= cfg.sw_pay_cutoff)
    )

    fi_df = (
        pd.DataFrame(
            {
                "feature": list(MODEL_FEATURES),
                "importance": np.round(final_model.feature_importances_, 4),
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    cv_metrics: dict[str, Any] = {
        "cv_strategy": f"GroupKFold(n_splits={actual_splits}, group=UWI)",
        "cored_wells": int(len(unique_wells)),
        "total_wells_predicted": int(merged["UWI"].nunique()),
        "labeled_samples": int(len(labeled)),
        "overall_accuracy": overall_acc,
        "overall_macro_f1": overall_macro_f1,
        "overall_weighted_f1": overall_weighted_f1,
        "folds": fold_records,
        "classification_report": cls_report,
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_model, save_dir / "lithology_rf_groupkfold.joblib")
        (save_dir / "cv_metrics.json").write_text(json.dumps(cv_metrics, indent=2), encoding="utf-8")
        fi_df.to_csv(save_dir / "feature_importances.csv", index=False)
        cm_df.to_csv(save_dir / "confusion_matrix.csv")

    return LithologyModelResult(
        model=final_model,
        predictions_df=merged,
        cv_metrics=cv_metrics,
        feature_importances=fi_df,
        confusion_matrix_df=cm_df,
    )
