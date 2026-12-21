"""Unit tests for leakage-safety guards, train-only feature filtering, and metrics."""

from __future__ import annotations

import math
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chainlet_eval import (
    assert_chronological_split,
    assert_no_prohibited_features,
    assert_one_day_horizon,
    directional_accuracy,
    drop_constant_and_duplicate_features,
    rmse,
)


class TestLeakageGuards:
    def test_accepts_clean_feature_names(self) -> None:
        assert_no_prohibited_features(["price", "price_lag1", "3:5_amo", "3:5_occ"])

    @pytest.mark.parametrize("bad_col", ["date", "year", "day", "target", "target_date", "price_change_target"])
    def test_rejects_prohibited_features(self, bad_col: str) -> None:
        with pytest.raises(ValueError, match="Prohibited leakage features"):
            assert_no_prohibited_features(["price", bad_col])

    def test_one_day_horizon_passes_for_next_day(self) -> None:
        assert_one_day_horizon(
            [date(2017, 11, 30), date(2017, 12, 1)],
            [date(2017, 12, 1), date(2017, 12, 2)],
        )

    def test_one_day_horizon_rejects_same_day_or_two_day_gap(self) -> None:
        with pytest.raises(ValueError, match="1-day horizon"):
            assert_one_day_horizon([date(2017, 12, 1)], [date(2017, 12, 1)])
        with pytest.raises(ValueError, match="1-day horizon"):
            assert_one_day_horizon([date(2017, 12, 1)], [date(2017, 12, 3)])

    def test_chronological_split_passes_and_rejects_overlap(self) -> None:
        assert_chronological_split(
            [date(2017, 10, 30), date(2017, 10, 31)],
            [date(2017, 11, 1), date(2017, 11, 30)],
            [date(2017, 12, 1), date(2017, 12, 31)],
        )
        with pytest.raises(ValueError, match="Training split overlaps"):
            assert_chronological_split(
                [date(2017, 11, 1)],
                [date(2017, 11, 1)],
                [date(2017, 12, 1)],
            )
        with pytest.raises(ValueError, match="Validation split overlaps"):
            assert_chronological_split(
                [date(2017, 10, 31)],
                [date(2017, 12, 1)],
                [date(2017, 12, 1)],
            )


class TestFeatureFilteringAndMetrics:
    def test_drops_constant_and_exact_duplicate_columns(self) -> None:
        cols = {
            "price": [10.0, 11.0, 12.0],
            "const": [5.0, 5.0, 5.0],
            "dup_of_price": [10.0, 11.0, 12.0],
            "chainlet_3_5": [1.0, 3.0, 2.0],
        }
        kept, constant, dupes = drop_constant_and_duplicate_features(cols)
        assert kept == ["price", "chainlet_3_5"]
        assert constant == ["const"]
        assert dupes == ["dup_of_price"]

    def test_rmse_exact_value(self) -> None:
        assert math.isclose(rmse([10.0, 20.0], [13.0, 16.0]), math.sqrt(12.5))

    def test_directional_accuracy_matches_sign(self) -> None:
        acc = directional_accuracy([10.0, -5.0, 3.0, -2.0], [1.0, -1.0, -1.0, -4.0])
        assert math.isclose(acc, 0.75)
