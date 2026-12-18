"""Typed lookup of agent operation names to transformation placeholders."""

from collections.abc import Callable, Mapping
from typing import Any, TypeAlias

import pandas as pd

from .cleaning import (
    deduplication,
    feature_selection,
    imputation,
    outlier_handling,
)
from .encoding import one_hot_encoding, ordinal_encoding, target_encoding
from .numerical import binning, min_max_scaling, pca, standardization
from .text import (
    lemmatization,
    stemming,
    stopword_removal,
    text_lowercase,
)

Transformation: TypeAlias = Callable[
    [pd.DataFrame, pd.DataFrame, Mapping[str, Any]],
    tuple[pd.DataFrame, pd.DataFrame],
]

TRANSFORMATIONS: dict[str, Transformation] = {
    "imputation": imputation,
    "outlier_handling": outlier_handling,
    "deduplication": deduplication,
    "feature_selection": feature_selection,
    "standardization": standardization,
    "min_max_scaling": min_max_scaling,
    "binning": binning,
    "pca": pca,
    "one_hot_encoding": one_hot_encoding,
    "ordinal_encoding": ordinal_encoding,
    "target_encoding": target_encoding,
    "text_lowercase": text_lowercase,
    "stopword_removal": stopword_removal,
    "stemming": stemming,
    "lemmatization": lemmatization,
}


def get_transformation(name: str) -> Transformation:
    """Return the transformation for ``name`` or raise ``KeyError``.

    Registered transformations currently raise ``NotImplementedError`` when
    called. Lookup alone does not execute them.
    """
    try:
        return TRANSFORMATIONS[name]
    except KeyError:
        raise KeyError(f"Unknown transformation: {name!r}") from None


def apply_operation(train_df, test_df, operation, *, label):
    if operation["type"] == "target_encoding":
        operation = {
            **operation,
            "parameters": {
                **operation["parameters"],
                "target_column": label,
            },
        }

    transform = get_transformation(operation["type"])
    return transform(train_df, test_df, operation)
