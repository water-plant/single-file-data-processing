"""Stubs for categorical feature encoding."""

from collections.abc import Mapping
from typing import Any

import pandas as pd
from sklearn.preprocessing import (
    OneHotEncoder,
    TargetEncoder,
)


def one_hot_encoding(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expand ``column`` into binary columns named by ``output_columns``."""
    column_list = [column]

    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore").set_output(
        transform="pandas"
    )
    train_ohe = enc.fit_transform(train_df[column_list])
    test_ohe = enc.transform(test_df[column_list])

    for df, encoded in (
        (train_df, train_ohe),
        (test_df, test_ohe),
    ):
        df.drop(columns=column_list, inplace=True)
        df[encoded.columns] = encoded

    return (
        train_df,
        test_df,
    )


def ordinal_encoding(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    column: str,
    mapping: Mapping[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encode ``column`` using the explicit ``parameters.mapping``."""

    train_df[column] = train_df[column].map(mapping)
    test_df[column] = test_df[column].map(mapping).fillna(-1)

    return (
        train_df,
        test_df,
    )


def target_encoding(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    column: str,
    target_type: str,
    target_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encode categories in ``column`` using an explicitly supplied target."""

    column_list = [column]

    enc = TargetEncoder(target_type=target_type, smooth="auto").set_output(
        transform="pandas"
    )
    train_te = enc.fit_transform(train_df[column_list], train_df[target_column])
    test_te = enc.transform(test_df[column_list])

    for df, encoded in (
        (train_df, train_te),
        (test_df, test_te),
    ):
        df.drop(columns=column_list, inplace=True)
        df[encoded.columns] = encoded

    return (
        train_df,
        test_df,
    )
