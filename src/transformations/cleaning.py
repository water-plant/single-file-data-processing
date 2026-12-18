"""Stubs for missing values, outliers, duplicates, and feature selection."""

from collections.abc import Mapping
from typing import Any, Literal

import pandas as pd
from sklearn.impute import SimpleImputer


def imputation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    column: str,
    strategy: Literal["mean", "median", "mode", "constant"],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill missing values in ``column`` using ``parameters.strategy``.

    Strategies are mean, median, mode, and constant. Constant imputation also
    needs a fill value in ``parameters``. ``output_columns`` names the result.
    """
    if strategy == "mode":
        strategy = "most_frequent"

    imputer = SimpleImputer(strategy=strategy)

    train_df[[column]] = imputer.fit_transform(train_df[[column]])
    test_df[[column]] = imputer.transform(test_df[[column]])

    return train_df, test_df


def outlier_handling(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    column: str,
    method: Literal["clip", "remove"],
    iqr_multiplier: int = 1.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove or clip outliers in ``column`` using ``parameters.method``.

    The operation must supply any required outlier bounds or detection settings
    in ``parameters`` and the expected ``output_columns``.
    """

    if method == "remove":
        for df in (train_df, test_df):
            if not df.index.is_unique:
                raise ValueError("Outlier removal requires unique row indices")

    if not 0 <= iqr_multiplier < float("inf"):
        raise ValueError("iqr_multiplier must be finite and nonnegative")

    values = train_df[column].dropna()
    if values.empty:
        raise ValueError(f"Cannot calculate outlier bounds for {column!r}")

    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - iqr_multiplier * iqr
    upper = q3 + iqr_multiplier * iqr

    def transform(df: pd.DataFrame) -> pd.DataFrame:
        if method == "clip":
            df[column] = df[column].clip(lower, upper)
        else:
            outliers = df[column].notna() & ~df[column].between(lower, upper)
            df.drop(index=df.index[outliers], inplace=True)

        return df

    return transform(train_df), transform(test_df)


def deduplication(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove duplicate rows as a dataset operation without ``column``.

    No parameters are required; the planner supplies empty ``parameters`` and
    ``output_columns`` collections.
    """
    for df in (train_df, test_df):
        df.drop_duplicates(inplace=True)

    return train_df, test_df


def feature_selection(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    column: str,
    reason: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop the requested ``column`` with a required ``parameters.reason``.

    ``output_columns`` lists the columns that should remain.
    """

    if not reason:
        raise ValueError("feature_selection requires a reason")

    for df in (train_df, test_df):
        df.drop(columns=[column], inplace=True)

    return train_df, test_df
