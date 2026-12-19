"""Prescribed continuous charge distributions approximated by midpoint quadrature.

The source geometry is three-dimensional; all quantities are in SI units.
"""
from dataclasses import dataclass
import numpy as np
from .electrostatics import PointCharge


@dataclass(frozen=True)
class UniformLineCharge:
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    total_charge: float

    def discretize(self, segments=200):
        """Represent a uniformly charged finite segment by midpoint point charges.

        Each charge has weight Q/N and is located at the midpoint of its
        segment. This approximates the field away from the physical line.
        """
        if isinstance(segments, bool) or not isinstance(segments, int) or segments < 1:
            raise ValueError("segments must be a positive integer")
        a = np.asarray(self.start, dtype=float)
        b = np.asarray(self.end, dtype=float)
        q = float(self.total_charge)
        if (a.shape != (3,) or b.shape != (3,)
                or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b))
                or not np.isfinite(q)):
            raise ValueError("endpoints must be finite 3D coordinates and charge finite")
        length = np.linalg.norm(b - a)
        if length == 0 or not np.isfinite(length):
            raise ValueError("line endpoints must be distinct and have finite separation")
        t = (np.arange(segments, dtype=float) + 0.5) / segments
        positions = a[None, :] + t[:, None] * (b - a)[None, :]
        return [PointCharge(q / segments, tuple(p)) for p in positions]


def line_axis_perpendicular_field(total_charge, length, distance):
    """Exact radial field at distance d from midpoint of a finite line.

    Line centered at origin, running along x; observation at (0,d,0), d>0.
    """
    q, length, d = map(float, (total_charge, length, distance))
    if not all(np.isfinite(v) for v in (q, length, d)) or length <= 0 or d <= 0:
        raise ValueError("require finite charge, positive length and distance")
    # E = k Q / [d sqrt(d^2 + (L/2)^2)].
    from .electrostatics import K_E
    return K_E * q / (d * np.hypot(d, length / 2))
