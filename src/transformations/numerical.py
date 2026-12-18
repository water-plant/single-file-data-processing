"""Stubs for numerical scaling, binning, and dimensionality reduction."""

from collections.abc import Mapping
from typing import Any, Literal, Optional

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, StandardScaler


def standardization(
    train_df: pd.DataFrame, test_df: pd.DataFrame, *, column: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scale ``column`` to approximately zero mean and unit standard deviation."""
    scaler = StandardScaler()

    train_df[[column]] = scaler.fit_transform(train_df[[column]])
    test_df[[column]] = scaler.transform(test_df[[column]])
    return train_df, test_df


def min_max_scaling(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    column: str,
    range: tuple[int, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scale ``column`` to ``parameters.range``, normally ``[0, 1]``."""
    scaler = MinMaxScaler(range)

    train_df[[column]] = scaler.fit_transform(train_df[[column]])
    test_df[[column]] = scaler.transform(test_df[[column]])
    return train_df, test_df


def binning(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    column: str,
    n_bins: int,
    strategy: Literal["mean", "median", "mode", "constant"],
    labels: Optional[list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Discretize ``column`` using required ``parameters.bins``.

    ``parameters.labels`` is optional; ``output_columns`` names the result.
    """

    discretizer = KBinsDiscretizer(
        n_bins=n_bins,
        encode="ordinal",
        strategy=strategy,
        subsample=None,
    )

    train_bins = discretizer.fit_transform(train_df[[column]])
    test_bins = discretizer.transform(test_df[[column]])

    if labels is not None:
        if len(labels) != discretizer.n_bins_[0]:
            raise ValueError("labels must match the actual number of bins")
        if len(set(labels)) != len(labels):
            raise ValueError("Bin labels must be unique")

    for df, encoded in (
        (train_df, train_bins),
        (test_df, test_bins),
    ):
        codes = encoded[:, 0].astype(int)
        df[column] = (
            codes
            if labels is None
            else pd.Categorical.from_codes(codes, categories=labels, ordered=True)
        )

    return train_df, test_df


def pca(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    columns: list[str],
    n_components: int,
    outputs: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reduce dimensionality using required ``parameters.n_components``.

    The operation identifies the input features and names the resulting
    components in ``output_columns``.
    """

    if not columns or len(set(columns)) != len(columns):
        raise ValueError("PCA requires distinct input columns")

    if len(outputs) != n_components or len(set(outputs)) != len(outputs):
        raise ValueError("Provide one unique name per PCA component")

    for df in (train_df, test_df):
        if set(outputs).intersection(df.columns):
            raise ValueError("PCA output names must be new columns")

    reducer = PCA(n_components=n_components, svd_solver="full")
    train_components = reducer.fit_transform(train_df[columns])
    test_components = reducer.transform(test_df[columns])

    for df, components in (
        (train_df, train_components),
        (test_df, test_components),
    ):
        df.drop(columns=columns, inplace=True)
        df[outputs] = components

    return train_df, test_df
