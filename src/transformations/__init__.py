"""Standalone preprocessing transformation scaffolding.

Transformations accept training and test DataFrames plus an agent operation
mapping, and return ``(transformed_train, transformed_test)``. Operations contain
``column``, ``parameters``, and ``output_columns``; dataset operations omit
``column``. Implementations must fit learned state on training data only and
reuse it to transform test data, without mutating either input. All
transformation bodies are currently placeholders.
"""

from .registry import TRANSFORMATIONS, Transformation, get_transformation

__all__ = ["TRANSFORMATIONS", "Transformation", "get_transformation"]
