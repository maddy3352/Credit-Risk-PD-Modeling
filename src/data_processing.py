"""Data processing utilities for credit risk modelling.

This module contains functions to compute weight of evidence (WOE) and
information value (IV) for continuous features and to apply WOE
transformations.  WOE is commonly used in credit risk models to create
monotonic relationships between binned predictors and the log‑odds of default.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, Tuple


def _compute_woe_iv_table(
    series: pd.Series, target: pd.Series, bins: int = 10
) -> Tuple[pd.DataFrame, float]:
    """Compute WOE and IV for a single continuous feature.

    The feature is binned into quantiles (equal frequency).  For each bin,
    the function calculates the proportion of defaults and non‑defaults and
    computes WOE and IV.

    Parameters
    ----------
    series: pd.Series
        Continuous feature values.
    target: pd.Series
        Binary target variable (1 = default, 0 = non‑default).
    bins: int
        Number of quantile bins to create.

    Returns
    -------
    Tuple[pd.DataFrame, float]
        A DataFrame with columns for the bin edges, event/non‑event counts,
        distribution, WOE, and IV contribution, and the total IV for the feature.
    """
    # Create quantile bins; use duplicates='drop' to avoid bins with identical edges
    try:
        binned, bin_edges = pd.qcut(series, q=bins, duplicates="drop", retbins=True)
    except ValueError:
        # If not enough unique values, fallback to pd.cut
        binned, bin_edges = pd.cut(series, bins=bins, retbins=True, include_lowest=True)

    df = pd.DataFrame({"bin": binned, "target": target})
    grouped = df.groupby("bin")

    total_good = (target == 0).sum()
    total_bad = (target == 1).sum()

    woe_list = []
    iv_total = 0.0
    rows = []
    for bin_cat, group in grouped:
        good = (group["target"] == 0).sum()
        bad = (group["target"] == 1).sum()
        # Avoid division by zero
        good_rate = good / total_good if total_good > 0 else 0
        bad_rate = bad / total_bad if total_bad > 0 else 0
        woe = np.log((bad_rate + 1e-6) / (good_rate + 1e-6))
        iv = (bad_rate - good_rate) * woe
        iv_total += iv
        rows.append({
            "bin": str(bin_cat),
            "good": good,
            "bad": bad,
            "good_rate": good_rate,
            "bad_rate": bad_rate,
            "woe": woe,
            "iv": iv,
        })
    table = pd.DataFrame(rows)
    return table, float(iv_total)


def calculate_woe_iv(
    df: pd.DataFrame, feature: str, target: str = "default", bins: int = 10
) -> Tuple[Dict[str, float], float, pd.DataFrame]:
    """Calculate WOE mapping and IV for a given feature.

    Parameters
    ----------
    df: pd.DataFrame
        Input DataFrame containing the feature and target.
    feature: str
        Name of the continuous feature to bin and transform.
    target: str
        Name of the binary target column (default = 1, non‑default = 0).
    bins: int
        Number of bins to create.

    Returns
    -------
    Tuple of (woe_mapping, iv, table)
        woe_mapping: dict mapping each bin interval (string) to its WOE value.
        iv: float, the total information value for the feature.
        table: pd.DataFrame detailing the bin statistics.
    """
    table, iv = _compute_woe_iv_table(df[feature], df[target], bins=bins)
    # Create a mapping from bin string to WOE
    woe_mapping = dict(zip(table["bin"], table["woe"]))
    return woe_mapping, iv, table


def apply_woe_transformation(
    df: pd.DataFrame, feature: str, woe_mapping: Dict[str, float], bins: int = 10
) -> pd.Series:
    """Apply WOE transformation to a continuous feature.

    The feature is binned using the same quantile bins used during the WOE
    calculation, and each bin is replaced by its corresponding WOE value.

    Parameters
    ----------
    df: pd.DataFrame
        DataFrame containing the feature.
    feature: str
        Name of the feature column.
    woe_mapping: dict
        Mapping from bin interval (string) to WOE.
    bins: int
        Number of bins used for quantile binning (should match the number used in
        ``calculate_woe_iv``).

    Returns
    -------
    pd.Series
        Series of WOE-transformed values.
    """
    # Create bins on the feature in the input data
    try:
        binned = pd.qcut(df[feature], q=bins, duplicates="drop")
    except ValueError:
        binned = pd.cut(df[feature], bins=bins, include_lowest=True)
    # Map each bin to its WOE; if bin label not found, default to 0
    return binned.astype(str).map(woe_mapping).fillna(0.0)