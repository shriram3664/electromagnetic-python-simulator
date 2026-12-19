"""Vectorized electrostatic fields and Matplotlib visualization on an XY plane."""
import numpy as np

from em_sim.physics import K_E


def field_grid_2d(charges, *, xlim=(-3, 3), ylim=(-3, 3), resolution=80, z=0.0):
    """Return X, Y, Ex, Ey, magnitude, and singularity mask.

    Charge positions are three-dimensional. The sampled plane is z=constant.
    At charge singularities, fields are NaN rather than silently regularized.
    """
    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution < 2:
        raise ValueError("resolution must be an integer >= 2")
    limits = np.asarray([*xlim, *ylim, z], dtype=float)
    if not np.all(np.isfinite(limits)) or xlim[0] >= xlim[1] or ylim[0] >= ylim[1]:
        raise ValueError("limits must be finite, increasing intervals")
    x = np.linspace(*xlim, resolution)
    y = np.linspace(*ylim, resolution)
    X, Y = np.meshgrid(x, y)
    Ex = np.zeros_like(X)
    Ey = np.zeros_like(Y)
    singular = np.zeros_like(X, dtype=bool)
    for charge in charges:
        q = float(charge.q)
        pos = np.asarray(charge.position, dtype=float)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)) or not np.isfinite(q):
            raise ValueError("charge and position must be finite; position must be 3D")
        if q == 0:
            continue
        dx, dy, dz = X - pos[0], Y - pos[1], z - pos[2]
        r2 = dx**2 + dy**2 + dz**2
        at_charge = r2 == 0
        singular |= at_charge
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            scale = np.where(at_charge, 0.0, K_E * q / (r2 * np.sqrt(r2)))
            Ex += scale * dx
            Ey += scale * dy
    Ex[singular] = np.nan
    Ey[singular] = np.nan
    magnitude = np.hypot(Ex, Ey)
    return X, Y, Ex, Ey, magnitude, singular


def plot_electric_field(charges, *, mode="stream", xlim=(-3, 3),
                        ylim=(-3, 3), resolution=80, z=0.0, ax=None):
    """Plot XY-plane field: mode='stream', 'quiver', or 'magnitude'.

    Returns (figure, axes). Matplotlib is an optional visualization dependency.
    """
    import matplotlib.pyplot as plt

    if mode not in ("stream", "quiver", "magnitude"):
        raise ValueError("mode must be 'stream', 'quiver', or 'magnitude'")
    charges = tuple(charges)
    X, Y, Ex, Ey, mag, singular = field_grid_2d(
        charges, xlim=xlim, ylim=ylim, resolution=resolution, z=z
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    else:
        fig = ax.figure

    if mode == "stream":
        # Normalizing direction prevents huge near-charge values dominating integration.
        safe = np.where(np.isfinite(mag) & (mag > 0), mag, np.inf)
        u = np.nan_to_num(Ex / safe)
        v = np.nan_to_num(Ey / safe)
        ax.streamplot(X[0], Y[:, 0], u, v, density=1.4,
                      color="teal", linewidth=1.1, arrowsize=1.0)
    elif mode == "quiver":
        stride = max(1, resolution // 22)
        safe = np.where(np.isfinite(mag) & (mag > 0), mag, np.inf)
        u = np.nan_to_num(Ex / safe)
        v = np.nan_to_num(Ey / safe)
        ax.quiver(X[::stride, ::stride], Y[::stride, ::stride],
                  u[::stride, ::stride], v[::stride, ::stride],
                  pivot="mid", color="teal")
    else:
        # Log scale reveals structure without saturation near point charges.
        values = np.log10(np.where(mag > 0, mag, np.nan))
        im = ax.pcolormesh(X, Y, values, shading="auto", cmap="viridis")
        fig.colorbar(im, ax=ax, label="log10(|E_xy| / (N/C))")

    for charge in charges:
        px, py, pz = charge.position
        if np.isclose(pz, z) and xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1]:
            ax.scatter(px, py, s=90, c="crimson" if charge.q > 0 else
                       "royalblue" if charge.q < 0 else "gray",
                       edgecolors="white", linewidths=0.8, zorder=5)
    ax.set(xlabel="x (m)", ylabel="y (m)", title=f"Electric field (z = {z:g} m)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return fig, ax
