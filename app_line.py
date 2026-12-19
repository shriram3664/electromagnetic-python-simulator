"""Experimental Streamlit interface for a uniformly charged finite line.

Run: python -m streamlit run app_line.py
"""
import io
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from em_sim.physics.distributions import UniformLineCharge, line_axis_perpendicular_field
from em_sim.visualization import plot_electric_field


st.set_page_config(page_title="Line Charge | EM Simulator", layout="wide")
st.title("Uniformly Charged Line")
st.caption("Numerical midpoint Coulomb integration | 2D slice of a 3D electric field")
with st.sidebar:
    st.header("Line geometry")
    q_nc = st.number_input("Total charge (nC)", value=2.0, step=0.5)
    st.write("Start (metres)")
    sx = st.number_input("Start x", value=-1.0)
    sy = st.number_input("Start y", value=0.0)
    sz = st.number_input("Start z", value=0.0)
    st.write("End (metres)")
    ex = st.number_input("End x", value=1.0)
    ey = st.number_input("End y", value=0.0)
    ez = st.number_input("End z", value=0.0)
    segments = st.slider("Charge elements", min_value=10, max_value=500, value=150, step=10)
    mode = st.selectbox("Plot type", ["stream", "quiver", "magnitude"])
    extent = st.number_input("Plot half-width (m)", min_value=0.1, value=3.0)
    plane_z = st.number_input("Plot plane z (m)", value=0.0)
    resolution = st.slider("Grid resolution", min_value=20, max_value=140, value=80, step=10)

st.write("The continuous line is approximated by equally charged elements at segment midpoints.")
if st.button("Plot line field", type="primary"):
    try:
        line = UniformLineCharge((sx, sy, sz), (ex, ey, ez), q_nc * 1e-9)
        sources = line.discretize(segments)
        fig, ax = plot_electric_field(
            sources, mode=mode, xlim=(-extent, extent),
            ylim=(-extent, extent), resolution=resolution, z=plane_z
        )
        # Overlay actual line geometry rather than hundreds of point markers.
        ax.plot([sx, ex], [sy, ey], color="black", linewidth=2.5, zorder=7,
                label="Line projection")
        ax.legend(loc="upper right")
        st.pyplot(fig)
        image = io.BytesIO()
        fig.savefig(image, format="png", dpi=160, bbox_inches="tight")
        st.download_button("Download PNG", image.getvalue(), "line_field.png", "image/png")
        plt.close(fig)
        st.caption("Numerical approximation: results near or on the line require care. "
                   "Source markers in the base plot show individual quadrature elements.")
    except (ValueError, TypeError, OverflowError) as exc:
        st.error(str(exc))
