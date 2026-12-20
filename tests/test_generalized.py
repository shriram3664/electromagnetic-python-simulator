import numpy as np
import pytest
from em_sim.physics.generalized import (
    sample_geometry, make_distribution, density_values, field_at_points,
    ChargeElements,
)
from em_sim.physics import PointCharge, electric_field

@pytest.mark.parametrize("shape", [
    "line","ring","disk","rectangle","cylindrical_shell",
    "spherical_shell","solid_cylinder","solid_sphere",
])
def test_presets_conserve_charge(shape):
    elements=make_distribution(shape,total_charge=2e-9,resolution=5)
    assert np.sum(elements.charges)==pytest.approx(2e-9)
    assert elements.positions.shape[1]==3

def test_custom_density_profile():
    elements=make_distribution("ring",density="1 + 0.5*cos(theta)",
                               total_charge=1e-9,resolution=20)
    assert np.sum(elements.charges)==pytest.approx(1e-9)
    assert np.max(elements.charges)>np.min(elements.charges)

def test_expression_rejects_arbitrary_python():
    with pytest.raises(ValueError):
        density_values("__import__('os').system('echo bad')",{"x":np.array([0.])})

def test_field_matches_existing_engine():
    elements=ChargeElements(np.array([[0.,0.,0.],[1.,0.,0.]]),
                            np.array([1e-9,-1e-9]))
    expected=electric_field([PointCharge(1e-9,(0,0,0)),
                             PointCharge(-1e-9,(1,0,0))],(0,1,0))
    np.testing.assert_allclose(field_at_points(elements,np.array([0.,1.,0.])),expected)

def test_singularity_mask():
    elements=ChargeElements(np.array([[0.,0.,0.]]),np.array([1e-9]))
    assert np.isnan(field_at_points(elements,np.array([0.,0.,0.]))).all()
