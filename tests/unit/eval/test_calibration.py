"""Agreement between RAGAS faithfulness and human yes / partly / no scores."""

from __future__ import annotations

import math

import pytest

from travel_agent.eval.calibration import agreement, bin_score, spearman


def test_bins() -> None:
    assert [bin_score(s, 0.5, 0.9) for s in (0.0, 0.49, 0.5, 0.89, 0.9, 1.0)] == [
        "no",
        "no",
        "partly",
        "partly",
        "yes",
        "yes",
    ]


def test_spearman_with_ties() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([0.1, 0.4, 0.4, 0.9], [0, 1, 1, 2]) == pytest.approx(1.0)
    assert math.isnan(spearman([1, 1, 1], [0, 1, 2]))
    with pytest.raises(ValueError):
        spearman([1], [1])


def test_agreement() -> None:
    result = agreement([1.0, 0.95, 0.7, 0.2, 1.0], ["yes", "yes", "partly", "no", "no"], 0.5, 0.9)
    assert result.n == 5
    assert result.agreement == pytest.approx(0.8)
    assert result.confusion["no"] == {"no": 1, "partly": 0, "yes": 1}
    assert -1 <= result.spearman <= 1
    with pytest.raises(ValueError, match="yes / partly / no"):
        agreement([1.0], ["maybe"], 0.5, 0.9)
