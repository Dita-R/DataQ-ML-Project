# File: columnOps.py
# Commit: expand column anonymization methods to support generalization suppression and multiple perturbation modes

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def is_identifier_column(column_name: str) -> bool:
    normalized_name = column_name.strip().lower()
    return "id" in normalized_name


def is_numeric_column(df: pd.DataFrame, column_name: str) -> bool:
    if column_name not in df.columns:
        return False

    return pd.api.types.is_numeric_dtype(df[column_name])


def is_string_column(df: pd.DataFrame, column_name: str) -> bool:
    if column_name not in df.columns:
        return False

    return pd.api.types.is_string_dtype(df[column_name]) or df[column_name].dtype == object


def can_generalize_column(df: pd.DataFrame, column_name: str) -> bool:
    if column_name not in df.columns:
        return False

    return is_numeric_column(df, column_name) or is_string_column(df, column_name)


def can_suppress_column(df: pd.DataFrame, column_name: str) -> bool:
    return column_name in df.columns


def can_perturb_column(df: pd.DataFrame, column_name: str) -> bool:
    if column_name not in df.columns:
        return False

    if is_identifier_column(column_name):
        return False

    return is_numeric_column(df, column_name)


def get_allowed_actions(df: pd.DataFrame, column_name: str) -> List[str]:
    actions: List[str] = ["Keep", "Drop"]

    if can_generalize_column(df, column_name):
        actions.append("Generalize")

    if can_suppress_column(df, column_name):
        actions.append("Suppress")

    if can_perturb_column(df, column_name):
        actions.append("Perturb")

    return actions


def get_all_column_actions(df: pd.DataFrame) -> Dict[str, List[str]]:
    action_map: Dict[str, List[str]] = {}

    for column_name in df.columns:
        action_map[column_name] = get_allowed_actions(df, column_name)

    return action_map


def get_default_action_config(action: str) -> Dict[str, Any]:
    if action == "Generalize":
        return {
            "generalize_mode": "auto",
            "numeric_bin_size": 10,
            "string_prefix_length": 4,
            "string_mask_char": "*",
        }

    if action == "Suppress":
        return {
            "suppress_value": "****",
        }

    if action == "Perturb":
        return {
            "perturb_mode": "gaussian",
            "noise_scale": 0.01,
            "random_seed": 42,
        }

    return {}


def generalize_numeric_series(series: pd.Series, bin_size: int = 10) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(series):
        raise ValueError("Numeric generalization can only be applied to numeric columns.")

    if bin_size <= 0:
        raise ValueError("bin_size must be greater than 0.")

    def generalize_value(value: Any) -> Any:
        if pd.isna(value):
            return np.nan

        numeric_value = float(value)
        lower_bound = int(np.floor(numeric_value / bin_size) * bin_size)
        upper_bound = lower_bound + bin_size - 1

        if float(numeric_value).is_integer():
            return f"{lower_bound}-{upper_bound}"

        return f"{float(lower_bound):.2f}-{float(upper_bound):.2f}"

    return series.apply(generalize_value)


def generalize_string_series(
    series: pd.Series,
    prefix_length: int = 4,
    mask_char: str = "*",
) -> pd.Series:
    if prefix_length < 0:
        raise ValueError("prefix_length must be 0 or greater.")

    if len(mask_char) != 1:
        raise ValueError("mask_char must be a single character.")

    def generalize_value(value: Any) -> Any:
        if pd.isna(value):
            return np.nan

        text_value = str(value)

        if len(text_value) <= prefix_length:
            return text_value

        masked_length = len(text_value) - prefix_length
        return text_value[:prefix_length] + (mask_char * masked_length)

    return series.apply(generalize_value)


def generalize_column(
    df: pd.DataFrame,
    column_name: str,
    *,
    generalize_mode: str = "auto",
    numeric_bin_size: int = 10,
    string_prefix_length: int = 4,
    string_mask_char: str = "*",
) -> pd.Series:
    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' does not exist.")

    series = df[column_name]

    resolved_mode = generalize_mode

    if generalize_mode == "auto":
        if is_numeric_column(df, column_name):
            resolved_mode = "numeric"
        elif is_string_column(df, column_name):
            resolved_mode = "string"
        else:
            raise ValueError(f"Column '{column_name}' cannot be generalized automatically.")

    if resolved_mode == "numeric":
        return generalize_numeric_series(series, bin_size=numeric_bin_size)

    if resolved_mode == "string":
        return generalize_string_series(
            series,
            prefix_length=string_prefix_length,
            mask_char=string_mask_char,
        )

    raise ValueError(f"Unsupported generalize_mode '{generalize_mode}' for column '{column_name}'.")


def suppress_column(series: pd.Series, suppress_value: Any = "****") -> pd.Series:
    def suppress_value_mapper(value: Any) -> Any:
        if pd.isna(value):
            return np.nan

        return suppress_value

    return series.apply(suppress_value_mapper)


def perturb_column(
    series: pd.Series,
    *,
    perturb_mode: str = "gaussian",
    noise_scale: float = 0.01,
    random_seed: int = 42,
) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(series):
        raise ValueError("Perturb can only be applied to numeric columns.")

    if noise_scale < 0:
        raise ValueError("noise_scale must be 0 or greater.")

    numeric_series = series.copy()
    non_null_values = numeric_series.dropna()

    if non_null_values.empty:
        return numeric_series

    generator = np.random.default_rng(random_seed)
    perturbed_series = numeric_series.astype(float).copy()

    if perturb_mode == "additive":
        noise = generator.normal(
            loc=0.0,
            scale=noise_scale,
            size=len(perturbed_series),
        )
        perturbed_series = perturbed_series + noise

    elif perturb_mode == "multiplicative":
        noise = generator.normal(
            loc=0.0,
            scale=noise_scale,
            size=len(perturbed_series),
        )
        perturbed_series = perturbed_series * (1.0 + noise)

    elif perturb_mode == "gaussian":
        standard_deviation = float(non_null_values.std())

        if standard_deviation == 0.0 or np.isnan(standard_deviation):
            standard_deviation = 1.0

        noise = generator.normal(
            loc=0.0,
            scale=standard_deviation * noise_scale,
            size=len(perturbed_series),
        )
        perturbed_series = perturbed_series + noise

    else:
        raise ValueError(f"Unsupported perturb_mode '{perturb_mode}'.")

    perturbed_series[series.isna()] = np.nan

    return perturbed_series


def apply_column_actions(
    df: pd.DataFrame,
    selected_actions: Dict[str, str],
    action_configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    output_df = pd.DataFrame(index=df.index)
    resolved_action_configs = action_configs or {}

    for column_name in df.columns:
        action = selected_actions.get(column_name, "Keep")
        config = resolved_action_configs.get(column_name, {})

        if action == "Drop":
            continue

        if action == "Generalize":
            if not can_generalize_column(df, column_name):
                raise ValueError(f"Column '{column_name}' cannot be generalized.")

            output_df[column_name] = generalize_column(
                df,
                column_name,
                generalize_mode=config.get("generalize_mode", "auto"),
                numeric_bin_size=int(config.get("numeric_bin_size", 10)),
                string_prefix_length=int(config.get("string_prefix_length", 4)),
                string_mask_char=str(config.get("string_mask_char", "*")),
            )
            continue

        if action == "Suppress":
            if not can_suppress_column(df, column_name):
                raise ValueError(f"Column '{column_name}' cannot be suppressed.")

            output_df[column_name] = suppress_column(
                df[column_name],
                suppress_value=config.get("suppress_value", "****"),
            )
            continue

        if action == "Perturb":
            if not can_perturb_column(df, column_name):
                raise ValueError(f"Column '{column_name}' cannot be perturbed.")

            output_df[column_name] = perturb_column(
                df[column_name],
                perturb_mode=str(config.get("perturb_mode", "gaussian")),
                noise_scale=float(config.get("noise_scale", 0.01)),
                random_seed=int(config.get("random_seed", 42)),
            )
            continue

        output_df[column_name] = df[column_name].copy()

    return output_df