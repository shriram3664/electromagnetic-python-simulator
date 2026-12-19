"""Run: python examples/plot_dipole.py"""
import matplotlib.pyplot as plt

from em_sim.physics import PointCharge
from em_sim.visualization import plot_electric_field

charges = [
    PointCharge(+1e-9, (-0.7, 0, 0)),
    PointCharge(-1e-9, (+0.7, 0, 0)),
]

fig, ax = plot_electric_field(charges, mode="stream", resolution=100)
plt.show()
