import numpy as np
import pytest

from em_sim.physics import PointCharge, electric_field
from em_sim.visualization import field_grid_2d


def test_grid_matches_point_engine():
    charges = [PointCharge(1e-9, (0, 0, 0)),
               PointCharge(-2e-9, (1, 1, 0.5))]
    X, Y, Ex, Ey, mag, mask = field_grid_2d(
        charges, xlim=(-2, 2), ylim=(-2, 2), resolution=12
    )
    for j, i in [(0, 0), (5, 6), (11, 11)]:
        reference = electric_field(charges, (X[j, i], Y[j, i], 0))
        np.testing.assert_allclose([Ex[j, i], Ey[j, i]], reference[:2])
    assert X.shape == Y.shape == Ex.shape == Ey.shape == mag.shape == mask.shape == (12, 12)


def test_singularity_is_masked():
    _, _, Ex, Ey, _, mask = field_grid_2d(
        [PointCharge(1e-9, (0, 0, 0))],
        xlim=(-1, 1), ylim=(-1, 1), resolution=3
    )
    assert mask[1, 1]
    assert np.isnan(Ex[1, 1]) and np.isnan(Ey[1, 1])


def test_empty_charges_zero_field():
    _, _, Ex, Ey, mag, mask = field_grid_2d([], resolution=5)
    assert not mask.any()
    assert np.all(Ex == 0) and np.all(Ey == 0) and np.all(mag == 0)


def test_invalid_resolution():
    with pytest.raises(ValueError):
        field_grid_2d([], resolution=1)


def test_plot_modes():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from em_sim.visualization import plot_electric_field
    charges = [PointCharge(1e-9, (-0.5, 0, 0)),
               PointCharge(-1e-9, (0.5, 0, 0))]
    for mode in ("stream", "quiver", "magnitude"):
        fig, ax = plot_electric_field(charges, mode=mode, resolution=25)
        assert fig is not None and ax is not None
        plt.close(fig)
