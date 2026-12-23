"""Planted mistakes cost points and are named; a hand's shake does not change the score."""
import pathlib, sys
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parent))
pytest.importorskip("numba")
import validate


def test_planted_faults_cost_ten_points_and_are_named():
    rows = validate.faults(); assert len(rows) == 40 and min(a - b for _, _, a, b, _ in rows) >= 10 and sum(r[4] for r in rows) >= 36, rows


def test_a_centimetre_does_not_matter():
    assert validate.stability(80, ("demo", 2))["under_3"] >= .95
