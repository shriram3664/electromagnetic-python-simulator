# Electromagnetic Python Simulator

A hybrid educational and research-oriented simulator. Version 0.1 starts with SI-unit point-charge electrostatics, following the seven-step method of Cristiano et al. (2019).

## Scope

v1: point charges, continuous line/ring/hollow-cylinder distributions, field and potential visualization, an interactive interface, and analytical validation. Magnetostatics and time-dependent electromagnetism are future extensions.

## Setup

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python examples/first_field.py
```

## Physics API

```python
from em_sim.physics import PointCharge, electric_field
E = electric_field([PointCharge(1e-9, (0, 0, 0))], (1, 0, 0))
```

Positions are in metres, charges in coulombs, electric field in N/C. A nonzero point charge at the observation point raises ValueError.

## Reference

K. L. Cristiano, A. Estupinan, D. A. Triana (2019), *Python script used as a simulator for the teaching of the electric field in electromagnetism course*, Journal of Physics: Conference Series 1247 012044. DOI: 10.1088/1742-6596/1247/1/012044.

## Interactive input interface (development branch)

Install the optional UI dependencies and launch from the repository root:

```bash
python -m pip install -e '.[dev]'
streamlit run app.py
```

The Streamlit app supports editable point-charge tables (q in nC, positions in metres),
presets, field-line/vector/magnitude views, adjustable plot extent and resolution,
2D slices at a chosen z-coordinate, and PNG export. The field calculation remains
3D, but the visualization shows only the x and y field components. Continuous
charge distributions and full 3D visualization are not implemented yet.
