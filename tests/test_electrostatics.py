import numpy as np
import pytest
from em_sim.physics import PointCharge, electric_field, K_E


def test_positive_charge():
    result = electric_field([PointCharge(1e-9, (0, 0, 0))], (1, 0, 0))
    np.testing.assert_allclose(result, [K_E * 1e-9, 0, 0])


def test_negative_charge():
    result = electric_field([PointCharge(-1e-9, (0, 0, 0))], (1, 0, 0))
    assert result[0] < 0


def test_symmetric_pair():
    charges = [PointCharge(1e-9, (-1, 0, 0)), PointCharge(1e-9, (1, 0, 0))]
    np.testing.assert_allclose(electric_field(charges, (0, 0, 0)), [0, 0, 0], atol=1e-12)


def test_superposition():
    charges = [PointCharge(1e-9, (0, 0, 0)), PointCharge(-2e-9, (0, 1, 0))]
    total, individual = electric_field(charges, (1, 1, 0), return_contributions=True)
    np.testing.assert_allclose(total, individual.sum(axis=0))


def test_singularity():
    with pytest.raises(ValueError):
        electric_field([PointCharge(1e-9, (0, 0, 0))], (0, 0, 0))


def test_empty_configuration():
    np.testing.assert_array_equal(electric_field([], (0, 0, 0)), [0, 0, 0])
