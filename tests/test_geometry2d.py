import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from em_sim.visualization.geometry2d import render_geometry

@pytest.mark.parametrize("name",[
    "Line","Ring","Disk","Rectangular sheet",
    "Cylindrical shell","Solid cylinder","Spherical shell","Solid sphere"
])
def test_geometry_rendering(name):
    spec={"name":name,"cx":0.0,"cy":0.0,"cz":0.0,
          "nx":1.0,"ny":0.0,"nz":0.0,
          "radius":1.0,"length":2.0,"width":2.0,"q_nc":2.0}
    fig,ax=plt.subplots()
    try:
        render_geometry(ax,spec)
        assert len(ax.lines)+len(ax.patches)>0
    finally:
        plt.close(fig)
