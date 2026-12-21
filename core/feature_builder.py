"""Exact feature-vector construction strictly matching recovered model schemas."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from core.model_loader import ModelInfo


def build_feature_dataframe(
    model_info: ModelInfo,
    normalized_inputs: Mapping[str, float],
) -> pd.DataFrame:
    """Build a 1-row DataFrame preserving exact model feature order."""
    missing = [f for f in model_info.feature_names_in if f not in normalized_inputs]
    if missing:
        raise ValueError(
            f"Cannot build feature vector for '{model_info.id}'; missing required features: {missing}"
        )
    row = {fname: float(normalized_inputs[fname]) for fname in model_info.feature_names_in}
    return pd.DataFrame([row], columns=list(model_info.feature_names_in), dtype=np.float64)


def build_batch_dataframe(
    model_info: ModelInfo,
    records: Sequence[Mapping[str, Any]] | pd.DataFrame,
) -> pd.DataFrame:
    """Build a multi-row DataFrame ordered strictly to model_info.feature_names_in.

    Computes current_magnitude and current_direction from uo/vo when absent in input records.
    """
    df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    if df.empty:
        raise ValueError("Input batch is empty.")

    if model_info.requires_derived_current and "uo" in df.columns and "vo" in df.columns:
        uo_vals = df["uo"].to_numpy(dtype=np.float64)
        vo_vals = df["vo"].to_numpy(dtype=np.float64)
        if "current_magnitude" in model_info.feature_names_in and "current_magnitude" not in df.columns:
            df["current_magnitude"] = np.hypot(uo_vals, vo_vals)
        if "current_direction" in model_info.feature_names_in and "current_direction" not in df.columns:
            df["current_direction"] = np.arctan2(vo_vals, uo_vals)

    missing = [f for f in model_info.feature_names_in if f not in df.columns]
    if missing:
        raise ValueError(
            f"Cannot build batch features for '{model_info.id}'; missing required columns: {missing}"
        )

    ordered = df.loc[:, list(model_info.feature_names_in)].astype(np.float64)
    if not np.all(np.isfinite(ordered.to_numpy())):
        raise ValueError(f"Batch features for '{model_info.id}' contain NaN or infinite values.")
    return ordered
