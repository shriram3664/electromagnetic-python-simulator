"""Interactive point-charge electric-field simulator.

Launch from the repository root with: streamlit run app.py
"""
import io
import math

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from em_sim.physics import PointCharge
from em_sim.visualization import plot_electric_field


PRESETS = {
    "Electric dipole": [
        {"q (nC)": 1.0, "x (m)": -0.7, "y (m)": 0.0, "z (m)": 0.0},
        {"q (nC)": -1.0, "x (m)": 0.7, "y (m)": 0.0, "z (m)": 0.0},
    ],
    "Single positive charge": [
        {"q (nC)": 1.0, "x (m)": 0.0, "y (m)": 0.0, "z (m)": 0.0},
    ],
    "Two positive charges": [
        {"q (nC)": 1.0, "x (m)": -0.7, "y (m)": 0.0, "z (m)": 0.0},
        {"q (nC)": 1.0, "x (m)": 0.7, "y (m)": 0.0, "z (m)": 0.0},
    ],
    "Quadrupole": [
        {"q (nC)": 1.0, "x (m)": -0.7, "y (m)": -0.7, "z (m)": 0.0},
        {"q (nC)": -1.0, "x (m)": 0.7, "y (m)": -0.7, "z (m)": 0.0},
        {"q (nC)": -1.0, "x (m)": -0.7, "y (m)": 0.7, "z (m)": 0.0},
        {"q (nC)": 1.0, "x (m)": 0.7, "y (m)": 0.7, "z (m)": 0.0},
    ],
}


def parse_charges(table):
    """Validate editable charge rows and convert nanocoulombs to coulombs."""
    columns = ("q (nC)", "x (m)", "y (m)", "z (m)")
    if table.empty:
        raise ValueError("Add at least one charge to plot a field.")
    charges = []
    for index, row in enumerate(table.to_dict("records"), start=1):
        try:
            values = [float(row[column]) for column in columns]
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Row {index}: all four entries must be numbers.") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Row {index}: values must be finite numbers.")
        q, x, y, z = values
        charges.append(PointCharge(q * 1e-9, (x, y, z)))
    return charges


def main():
    st.set_page_config(page_title="Electromagnetic Python Simulator", layout="wide")
    st.title("Electromagnetic Python Simulator")
    st.caption("Point-charge electrostatics | SI units | 2D slices of a 3D field")

    with st.sidebar:
        st.header("Configuration")
        preset = st.selectbox("Load preset", list(PRESETS))
        if st.button("Load selected preset", use_container_width=True):
            st.session_state["charge_rows"] = pd.DataFrame(PRESETS[preset])
            st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
        st.header("Plot settings")
        mode = st.selectbox("Plot type", ["stream", "quiver", "magnitude"],
                            format_func=lambda s: {"stream": "Field lines", "quiver": "Vector arrows", "magnitude": "Field magnitude"}[s])
        extent = st.number_input("Half-width of square plot (m)", min_value=0.1, value=3.0, step=0.5)
        resolution = st.slider("Grid resolution", 20, 160, 80, 10)
        plane_z = st.number_input("Plot plane z (m)", value=0.0, step=0.1)

    if "charge_rows" not in st.session_state:
        st.session_state["charge_rows"] = pd.DataFrame(PRESETS["Electric dipole"])
    if "editor_version" not in st.session_state:
        st.session_state["editor_version"] = 0

    st.subheader("Charges")
    st.write("Enter one charge per row. Add or delete rows using the table controls. Positive charges are red; negative charges are blue.")
    edited = st.data_editor(
        st.session_state["charge_rows"],
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        key=f"charge_editor_{st.session_state['editor_version']}",
        column_config={column: st.column_config.NumberColumn(column, required=True, format="%.4f")
                       for column in ("q (nC)", "x (m)", "y (m)", "z (m)")},
    )
    st.caption("Only the x and y components are plotted. Sources can have arbitrary z positions.")
    if st.button("Plot electric field", type="primary"):
        try:
            charges = parse_charges(edited)
            fig, ax = plot_electric_field(charges, mode=mode, resolution=resolution,
                                          xlim=(-extent, extent), ylim=(-extent, extent), z=plane_z)
        except (ValueError, TypeError, OverflowError) as exc:
            st.error(f"Unable to plot: {exc}")
        else:
            st.pyplot(fig)
            image = io.BytesIO()
            fig.savefig(image, format="png", dpi=180, bbox_inches="tight")
            st.download_button("Download PNG", data=image.getvalue(), file_name="electric_field.png", mime="image/png")
            plt.close(fig)
    st.info("Continuous line, ring, and cylinder distributions and full 3D plotting are planned for future versions.")


if __name__ == "__main__":
    main()
