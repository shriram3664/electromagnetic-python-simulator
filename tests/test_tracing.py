import numpy as np
import pytest

from em_sim.physics import PointCharge, electric_field
from em_sim.physics.tracing import trace_electric_field


def test_single_charge_seven_step_trace():
    charge = PointCharge(1e-9, (0, 0, 0))
    trace = trace_electric_field([charge], (1, 0, 0))
    item = trace.charges[0]
    np.testing.assert_array_equal(item.displacement, [1, 0, 0])
    assert item.distance == 1
    np.testing.assert_array_equal(item.unit_vector, [1, 0, 0])
    np.testing.assert_allclose(item.field, trace.total_field)
    assert trace.magnitude == pytest.approx(np.linalg.norm(trace.total_field))


def test_superposition_matches_existing_api():
    charges = [PointCharge(1e-9, (0, 0, 0)),
               PointCharge(-2e-9, (0, 1, 0))]
    trace = trace_electric_field(charges, (1, 1, 0))
    np.testing.assert_allclose(
        trace.total_field, electric_field(charges, (1, 1, 0))
    )
    np.testing.assert_allclose(
        sum((item.field for item in trace.charges), np.zeros(3)),
        trace.total_field,
    )


def test_zero_charge_at_observation_point():
    trace = trace_electric_field([PointCharge(0, (0, 0, 0))], (0, 0, 0))
    assert trace.charges[0].unit_vector is None
    np.testing.assert_array_equal(trace.total_field, np.zeros(3))


def test_nonzero_charge_at_observation_point_raises():
    with pytest.raises(ValueError):
        trace_electric_field([PointCharge(1e-9, (0, 0, 0))], (0, 0, 0))


def test_empty_configuration():
    trace = trace_electric_field([], (0, 0, 0))
    assert trace.charges == ()
    assert trace.magnitude == 0
