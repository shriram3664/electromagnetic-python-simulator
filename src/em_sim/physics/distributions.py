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


@dataclass(frozen=True)
class UniformRingCharge:
    """Uniformly charged circular ring in an arbitrarily oriented 3D plane.

    The normal vector specifies the plane's orientation, not its magnitude.
    """
    center: tuple[float, float, float]
    radius: float
    total_charge: float
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def discretize(self, segments=200):
        """Approximate the ring by equal charges at angular segment midpoints."""
        if isinstance(segments, bool) or not isinstance(segments, int) or segments < 3:
            raise ValueError("segments must be an integer >= 3")
        center = np.asarray(self.center, dtype=float)
        normal = np.asarray(self.normal, dtype=float)
        radius = float(self.radius)
        q = float(self.total_charge)
        if (center.shape != (3,) or normal.shape != (3,)
                or not np.all(np.isfinite(center)) or not np.all(np.isfinite(normal))
                or not np.isfinite(radius) or not np.isfinite(q) or radius <= 0):
            raise ValueError("center and normal must be finite 3D vectors; radius positive")
        length = np.linalg.norm(normal)
        if length == 0 or not np.isfinite(length):
            raise ValueError("normal vector must be nonzero")
        n = normal / length

        # Build orthonormal axes u, v in the plane perpendicular to n.
        helper = np.eye(3)[np.argmin(np.abs(n))]
        u = np.cross(n, helper)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)

        theta = 2 * np.pi * (np.arange(segments) + 0.5) / segments
        positions = (center[None, :]
                     + radius * np.cos(theta)[:, None] * u[None, :]
                     + radius * np.sin(theta)[:, None] * v[None, :])
        return [PointCharge(q / segments, tuple(p)) for p in positions]


def ring_axial_field(total_charge, radius, axial_distance):
    """Exact signed field component along a ring's axis in free space."""
    from .electrostatics import K_E
    q, radius, z = map(float, (total_charge, radius, axial_distance))
    if not all(np.isfinite(v) for v in (q, radius, z)) or radius <= 0:
        raise ValueError("charge and distance must be finite; radius positive")
    return K_E * q * z / (radius**2 + z**2)**1.5
