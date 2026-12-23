"""Planted mistakes cost points and are named; a hand's shake does not change the score."""
import pathlib, sys
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parent))
pytest.importorskip("numba")
import validate


def test_planted_faults_cost_ten_points_and_are_named():
    """Twelve faults in ten good shots each. Every one must cost points; a line that only just touches the head costs less than ten."""
    rows = validate.faults(); small = [r for r in rows if r[2] - r[3] < 10]; assert len(rows) == 120 and not [r for r in rows if r[2] - r[3] < 3], small
    assert len(small) <= 6 and sum(r[4] for r in rows) >= 110, (small, [r for r in rows if not r[4]])


def test_a_centimetre_does_not_matter():
    assert validate.stability(80, ("demo", 2))["under_3"] >= .95
