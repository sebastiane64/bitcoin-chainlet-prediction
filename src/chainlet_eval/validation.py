"""Leakage-safety guards, train-only feature filtering, and evaluation metrics.

Pure standard-library implementation mirroring the validation assertions inside
``bitcoin_chainlet_prediction.ipynb`` so tests run cleanly without heavy ML deps.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, timedelta

PROHIBITED_FEATURES = frozenset(
    {"date", "year", "day", "target", "target_date", "price_change_target"}
)


def assert_no_prohibited_features(feature_columns: Iterable[str]) -> None:
    """Raise ``ValueError`` if any calendar/target leakage column is present."""
    found = sorted(PROHIBITED_FEATURES.intersection(feature_columns))
    if found:
        raise ValueError(f"Prohibited leakage features detected: {found}")


def assert_one_day_horizon(feature_dates: Sequence[date], target_dates: Sequence[date]) -> None:
    """Verify every target date is exactly one calendar day after its feature date."""
    if len(feature_dates) != len(target_dates):
        raise ValueError("feature_dates and target_dates must have equal length")
    for f_date, t_date in zip(feature_dates, target_dates):
        if t_date - f_date != timedelta(days=1):
            raise ValueError(f"Expected 1-day horizon, got {f_date} -> {t_date}")


def assert_chronological_split(
    train_target_dates: Sequence[date],
    val_target_dates: Sequence[date],
    test_target_dates: Sequence[date],
) -> None:
    """Verify strict chronological ordering with zero overlap across splits."""
    if not train_target_dates or not val_target_dates or not test_target_dates:
        raise ValueError("All splits must be non-empty")
    if max(train_target_dates) >= min(val_target_dates):
        raise ValueError("Training split overlaps or follows validation split")
    if max(val_target_dates) >= min(test_target_dates):
        raise ValueError("Validation split overlaps or follows test split")


def drop_constant_and_duplicate_features(
    train_columns: Mapping[str, Sequence[float]],
) -> tuple[list[str], list[str], list[str]]:
    """Identify constant and exact-duplicate features using training data only.

    Returns ``(kept_features, constant_features, duplicate_features)``.
    """
    constant: list[str] = []
    non_constant: list[str] = []
    for name, values in train_columns.items():
        if len(set(values)) <= 1:
            constant.append(name)
        else:
            non_constant.append(name)

    kept: list[str] = []
    duplicates: list[str] = []
    seen: set[tuple[float, ...]] = set()
    for name in non_constant:
        sig = tuple(train_columns[name])
        if sig in seen:
            duplicates.append(name)
        else:
            seen.add(sig)
            kept.append(name)
    return kept, constant, duplicates


def rmse(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Compute root mean squared error between equal-length sequences."""
    if not actual or len(actual) != len(predicted):
        raise ValueError("actual and predicted must be non-empty and equal length")
    mse = sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual)
    return math.sqrt(mse)


def directional_accuracy(actual_changes: Sequence[float], predicted_changes: Sequence[float]) -> float:
    """Fraction of periods where predicted and actual changes share the same sign."""
    if not actual_changes or len(actual_changes) != len(predicted_changes):
        raise ValueError("actual_changes and predicted_changes must be non-empty and equal length")

    def _sign(x: float) -> int:
        return 1 if x > 0 else (-1 if x < 0 else 0)

    matches = sum(_sign(a) == _sign(p) for a, p in zip(actual_changes, predicted_changes))
    return matches / len(actual_changes)
