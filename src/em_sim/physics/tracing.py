"""Educational seven-step tracing for point-charge electrostatics.

Based on Cristiano et al. (2019), Section 2. All quantities use SI units.
"""
from dataclasses import dataclass

import numpy as np

from .electrostatics import K_E, electric_field


@dataclass(frozen=True)
class ChargeTrace:
    """Intermediate vectors and field from one source charge."""

    charge: float
    charge_position: np.ndarray
    displacement: np.ndarray
    distance: float
    unit_vector: np.ndarray | None
    field: np.ndarray


@dataclass(frozen=True)
class FieldTrace:
    """Observation point, individual traces, and resultant field."""

    observation_point: np.ndarray
    charges: tuple[ChargeTrace, ...]
    total_field: np.ndarray
    magnitude: float


def trace_electric_field(charges, observation_point):
    """Explain the Coulomb calculation without changing electric_field's API.

    A zero charge coincident with the observation point has zero field and
    no defined direction (unit_vector=None).
    """
    charges = tuple(charges)
    p = np.asarray(observation_point, dtype=float)
    # Reuse the existing engine for input validation and singularity handling.
    total, contributions = electric_field(
        charges, observation_point, return_contributions=True
    )
    traces = []
    for charge, field in zip(charges, contributions):
        position = np.asarray(charge.position, dtype=float)
        displacement = p - position
        distance = float(np.linalg.norm(displacement))
        unit = displacement / distance if distance != 0 else None
        traces.append(
            ChargeTrace(
                charge=float(charge.q),
                charge_position=position.copy(),
                displacement=displacement.copy(),
                distance=distance,
                unit_vector=None if unit is None else unit.copy(),
                field=field.copy(),
            )
        )
    return FieldTrace(
        observation_point=p.copy(),
        charges=tuple(traces),
        total_field=total.copy(),
        magnitude=float(np.linalg.norm(total)),
    )
