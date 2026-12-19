"""Run: python examples/plot_line.py"""
import matplotlib.pyplot as plt
from em_sim.physics.distributions import UniformLineCharge
from em_sim.visualization import plot_electric_field

line = UniformLineCharge((-1, 0, 0), (1, 0, 0), 2e-9)
charges = line.discretize(200)
fig, ax = plot_electric_field(charges, mode="stream", resolution=100)
ax.plot([-1, 1], [0, 0], color="crimson", linewidth=4, zorder=6)
ax.set_title("Uniformly charged finite line (+2 nC)")
plt.show()
