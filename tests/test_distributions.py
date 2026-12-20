import numpy as np
import pytest
from em_sim.physics import electric_field
from em_sim.physics.distributions import (
    UniformLineCharge, line_axis_perpendicular_field,
)


def test_midpoint_geometry_and_charge_conservation():
    line = UniformLineCharge((-1, 0, 0), (1, 0, 0), 4e-9)
    charges = line.discretize(4)
    np.testing.assert_allclose([c.position[0] for c in charges],
                               [-0.75, -0.25, 0.25, 0.75])
    assert sum(c.q for c in charges) == pytest.approx(4e-9)


@pytest.mark.parametrize("segments", [20, 100, 400])
def test_line_field_converges_to_analytic(segments):
    line = UniformLineCharge((-1, 0, 0), (1, 0, 0), 2e-9)
    e = electric_field(line.discretize(segments), (0, 1, 0))
    reference = line_axis_perpendicular_field(2e-9, 2, 1)
    assert abs(e[0]) < 1e-10
    assert abs(e[2]) < 1e-10
    # Midpoint quadrature converges; tighter tolerance with more segments.
    assert abs(e[1] - reference) / abs(reference) < 0.1 / segments


def test_reverse_endpoints_same_field():
    a = UniformLineCharge((-1, 0, 0), (1, 0, 0), 1e-9)
    b = UniformLineCharge((1, 0, 0), (-1, 0, 0), 1e-9)
    np.testing.assert_allclose(
        electric_field(a.discretize(50), (0, 2, 0)),
        electric_field(b.discretize(50), (0, 2, 0)), rtol=1e-7, atol=1e-12)


def test_invalid_line_rejected():
    with pytest.raises(ValueError):
        UniformLineCharge((0, 0, 0), (0, 0, 0), 1e-9).discretize()
    with pytest.raises(ValueError):
        UniformLineCharge((0, 0, 0), (1, 0, 0), 1e-9).discretize(0)
