
"""Point-charge electrostatics in SI units."""

from dataclasses import dataclass # dataclass decorator is a class decorator that automatically generates special methods like __init__() and __repr__() for classes.
import numpy as np


EPSILON_0 = 8.8541878128e-12
K_E = 1.0 / (4.0 * np.pi * EPSILON_0)


@dataclass(frozen=True) # frozen means that the instances of the class are immutable after creation.
class PointCharge:
    q: float  # coulombs
    position: tuple[float, float, float]  # metres


def electric_field(charges, observation_point, *, return_contributions=False): # the asterisk (*) indicates that return_contributions is a keyword-only argument, meaning it must be specified by name when calling the function.
    """Return E in N/C at a 3D observation point.

    A nonzero charge at the observation point raises ValueError.
    """

    p = np.asarray(observation_point, dtype=float)

    # asarray is faster than array because it does not copy the data if the input is already an ndarray.
    # dtype=float ensures that the array is of type float, which is necessary for calculations involving physical quantities.

    if p.shape != (3,) or not np.all(np.isfinite(p)): # if the shape of p is not (3,) or if any of the coordinates are not finite, raise a ValueError.
        raise ValueError("observation_point must contain three finite coordinates")


    contributions = []

    for charge in charges:

        q = float(charge.q)

        r = np.asarray(charge.position, dtype=float) # convert the position of the charge to a numpy array of type float

        if r.shape != (3,) or not np.all(np.isfinite(r)) or not np.isfinite(q):
            raise ValueError("Charge and position must be finite; position must be 3D")


        displacement = p - r # vector from charge to observation point

        distance = np.linalg.norm(displacement) # calculate the Euclidean distance between the charge and the observation point

        # linalg.norm computes the Frobenius norm, which is the square root of the sum of the squares of the elements in the array. In this case, it calculates the distance between the charge and the observation point.
        # If the distance is zero and the charge is nonzero, raise a ValueError because the electric field is undefined at that point.

        if distance == 0 and q != 0:
            raise ValueError("Electric field undefined at a nonzero point charge")


        contribution = np.zeros(3) if q == 0 else K_E * q * displacement / distance**3 # calculate the electric field contribution from this charge using Coulomb's law. If the charge is zero, the contribution is a zero vector.

        contributions.append(contribution) # append the contribution to the list of contributions


    components = np.array(contributions, dtype=float).reshape(-1, 3) # convert the list of contributions to a numpy array and reshape it to have 3 columns (one for each component of the electric field vector)

    total = np.sum(components, axis=0) # sum the contributions from all charges to get the total electric field at the observation point


    return (total, components) if return_contributions else total # return the total electric field, and optionally the individual contributions if return_contributions is True
