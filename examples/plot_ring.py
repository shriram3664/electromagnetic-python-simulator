"""Run: python examples/plot_ring.py"""
import matplotlib.pyplot as plt

from em_sim.physics.distributions import UniformRingCharge
from em_sim.visualization import plot_electric_field

ring = UniformRingCharge(center=(0, 0, 0), radius=1.0, total_charge=2e-9)
charges = ring.discretize(200)

# Plot in a plane perpendicular to the ring's plane, to see its axial field.
fig, ax = plot_electric_field(charges, mode="stream",
                              xlim=(-3, 3), ylim=(-3, 3), resolution=100)
ax.set_title("Uniformly charged ring (+2 nC), XY slice")
plt.show()
