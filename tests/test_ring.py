import numpy as np
import pytest

from em_sim.physics import electric_field
from em_sim.physics.distributions import UniformRingCharge, ring_axial_field


def test_ring_charge_conservation_and_radius():
    ring = UniformRingCharge((1, 2, 3), 2, 8e-9)
    elements = ring.discretize(8)
    assert len(elements) == 8
    assert sum(e.q for e in elements) == pytest.approx(8e-9)
    for e in elements:
        assert np.linalg.norm(np.asarray(e.position) - [1, 2, 3]) == pytest.approx(2)


def test_ring_axial_field():
    ring = UniformRingCharge((0, 0, 0), 1, 2e-9)
    e = electric_field(ring.discretize(100), (0, 0, 2))
    np.testing.assert_allclose(e, [0, 0, ring_axial_field(2e-9, 1, 2)], atol=1e-10)


def test_tilted_ring_is_perpendicular_to_normal():
    ring = UniformRingCharge((1, 2, 3), 2, 1e-9, normal=(1, 2, 3))
    n = np.array([1, 2, 3], dtype=float)
    for charge in ring.discretize(12):
        displacement = np.asarray(charge.position) - [1, 2, 3]
        assert np.dot(displacement, n) == pytest.approx(0, abs=1e-12)


def test_invalid_ring_geometry():
    with pytest.raises(ValueError):
        UniformRingCharge((0, 0, 0), 0, 1e-9).discretize()
    with pytest.raises(ValueError):
        UniformRingCharge((0, 0, 0), 1, 1e-9, normal=(0, 0, 0)).discretize()
