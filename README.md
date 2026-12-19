# Electromagnetic Python Simulator

An interactive Python simulator for visualizing electrostatic fields from arbitrary point-charge configurations. Version 0.2.0 adds 2D field visualization and a Streamlit input interface.

## Features (v0.2.0)

- Point charges with positions in three-dimensional Cartesian coordinates (metres) and charge in coulombs.
- Coulomb-law superposition and vectorized evaluation over a 2D grid at a chosen z-coordinate.
- Streamline, normalized vector-arrow, and logarithmic in-plane field-magnitude plots.
- Streamlit editor with point-charge presets, configurable plotting range and resolution, and PNG export.
- Basic automated tests for the physics engine, visualization, and input parsing.

The current visualization displays Ex and Ey on an XY slice. It does not show the full 3D vector field.

## Install and run

Requires Python 3.10 or newer and a compatible scientific Python environment.

```bash
python -m pip install -e '.[ui]'
python -m streamlit run app.py
```

To run tests:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

For a standalone Matplotlib example:

```bash
python examples/plot_dipole.py
```

## Physics API

```python
from em_sim.physics import PointCharge, electric_field

E = electric_field([PointCharge(1e-9, (0, 0, 0))], (1, 0, 0))
```

Positions are in metres, charges in coulombs, and electric field in N/C. A nonzero point charge at the observation point raises ValueError.

## Next milestone

Continuous prescribed charge distributions (starting with a finite uniformly charged line), followed by rings and other geometries, using numerical Coulomb integration. Full 3D visualization is planned.

## Reference

K. L. Cristiano, A. Estupinan, D. A. Triana (2019), *Python script used as a simulator for the teaching of the electric field in electromagnetism course*, Journal of Physics: Conference Series 1247 012044. DOI: 10.1088/1742-6596/1247/1/012044.
