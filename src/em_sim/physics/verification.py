"""Analytical reference fields and quantitative comparison utilities.

Reference equations are intentionally independent of the simulation engine.
All distances are metres, charges coulombs, and fields N/C.
"""
from dataclasses import dataclass
import numpy as np

REFERENCE_EPSILON_0 = 8.8541878128e-12
REFERENCE_K = 1.0 / (4.0 * np.pi * REFERENCE_EPSILON_0)


def point_charge_axis_field(q, distance):
    """Signed x-component for a charge at the origin, evaluated at x>0."""
    distance = float(distance)
    if not np.isfinite(distance) or distance <= 0 or not np.isfinite(q):
        raise ValueError("distance must be positive and inputs finite")
    return REFERENCE_K * float(q) / distance**2


def axial_dipole_field(q, half_separation, x):
    """Ex for +q at x=+a and -q at x=-a, with x>a>0."""
    q, a, x = map(float, (q, half_separation, x))
    if not all(map(np.isfinite, (q, a, x))) or a <= 0 or x <= a:
        raise ValueError("require finite values with x > half_separation > 0")
    return REFERENCE_K * q * (1.0 / (x-a)**2 - 1.0 / (x+a)**2)


@dataclass(frozen=True)
class ErrorReport:
    absolute_error: float
    relative_error: float | None
    within_tolerance: bool


def compare_fields(simulated, reference, *, atol=1e-12, rtol=1e-10):
    """Compare 3D vectors; relative error is undefined for zero reference."""
    a, b = np.asarray(simulated, dtype=float), np.asarray(reference, dtype=float)
    if a.shape != (3,) or b.shape != (3,) or not (
        np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    ):
        raise ValueError("fields must be finite three-component vectors")
    if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("tolerances must be finite and nonnegative")
    error = float(np.linalg.norm(a - b))
    reference_norm = float(np.linalg.norm(b))
    return ErrorReport(
        absolute_error=error,
        relative_error=error / reference_norm if reference_norm else None,
        within_tolerance=error <= atol + rtol * reference_norm,
    )
