import numpy as np
import pytest

from em_sim.physics import PointCharge, electric_field
from em_sim.physics.verification import (
    axial_dipole_field, compare_fields, point_charge_axis_field,
)


@pytest.mark.parametrize("distance", [0.5, 1.0, 2.0, 4.0])
def test_inverse_square_against_reference(distance):
    simulated = electric_field([PointCharge(1e-9, (0, 0, 0))], (distance, 0, 0))
    expected = np.array([point_charge_axis_field(1e-9, distance), 0, 0])
    assert compare_fields(simulated, expected).within_tolerance


def test_inverse_square_ratio():
    charge = [PointCharge(1e-9, (0, 0, 0))]
    e1 = np.linalg.norm(electric_field(charge, (1, 0, 0)))
    e2 = np.linalg.norm(electric_field(charge, (2, 0, 0)))
    assert e1 / e2 == pytest.approx(4.0)


def test_axial_dipole_analytical():
    q, a, x = 1e-9, 0.25, 2.0
    charges = [PointCharge(q, (a, 0, 0)), PointCharge(-q, (-a, 0, 0))]
    actual = electric_field(charges, (x, 0, 0))
    expected = np.array([axial_dipole_field(q, a, x), 0, 0])
    assert compare_fields(actual, expected).within_tolerance


def test_symmetric_pair_cancels():
    charges = [PointCharge(1e-9, (-1, 0, 0)),
               PointCharge(1e-9, (1, 0, 0))]
    result = compare_fields(electric_field(charges, (0, 0, 0)), [0, 0, 0])
    assert result.relative_error is None
    assert result.within_tolerance


def test_error_report_detects_mismatch():
    report = compare_fields([2, 0, 0], [1, 0, 0], atol=0, rtol=0)
    assert report.absolute_error == pytest.approx(1)
    assert report.relative_error == pytest.approx(1)
    assert not report.within_tolerance


def test_reference_rejects_invalid_geometry():
    with pytest.raises(ValueError):
        axial_dipole_field(1e-9, 1, 0.5)
