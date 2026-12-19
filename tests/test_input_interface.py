import pandas as pd
import pytest
from app import parse_charges


def test_parse_charges_converts_nanocoulombs():
    result = parse_charges(pd.DataFrame([{"q (nC)": 2, "x (m)": 1, "y (m)": 2, "z (m)": 3}]))
    assert result[0].q == pytest.approx(2e-9)
    assert result[0].position == (1.0, 2.0, 3.0)


def test_parse_charges_rejects_missing_values():
    with pytest.raises(ValueError):
        parse_charges(pd.DataFrame([{"q (nC)": None, "x (m)": 0, "y (m)": 0, "z (m)": 0}]))


def test_parse_charges_rejects_empty_table():
    with pytest.raises(ValueError):
        parse_charges(pd.DataFrame())
