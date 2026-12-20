"""Unified charge-distribution interface (v0.3.0 development).

Run: python -m streamlit run app_distributions.py
"""
import io
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from em_sim.physics.generalized import ChargeElements, make_distribution, field_at_points
from em_sim.visualization.geometry2d import render_geometry

SHAPES = {
    "Line": ("line", "1D"),
    "Ring": ("ring", "1D"),
    "Disk": ("disk", "2D"),
    "Rectangular sheet": ("rectangle", "2D"),
    "Cylindrical shell": ("cylindrical_shell", "2D"),
    "Spherical shell": ("spherical_shell", "2D"),
    "Solid cylinder": ("solid_cylinder", "3D"),
    "Solid sphere": ("solid_sphere", "3D"),
}
DEFAULTS = {"name":"Ring","cx":0.0,"cy":0.0,"cz":0.0,
            "nx":0.0,"ny":0.0,"nz":1.0,"radius":1.0,"length":2.0,
            "width":2.0,"q_nc":2.0,"density":"1","resolution":12}
POINT_COLS=["q (nC)","x (m)","y (m)","z (m)"]


def build_sources(specs, point_rows):
    all_p=[]; all_q=[]; groups=[]
    for index,spec in enumerate(specs):
        shape,dim=SHAPES[spec["name"]]
        geometry=dict(center=(spec["cx"],spec["cy"],spec["cz"]),
                      normal=(spec["nx"],spec["ny"],spec["nz"]),
                      radius=spec["radius"],length=spec["length"],
                      width=spec["width"],resolution=spec["resolution"])
        elements=make_distribution(shape,density=spec["density"],
                                   total_charge=spec["q_nc"]*1e-9,**geometry)
        all_p.append(elements.positions);all_q.append(elements.charges)
        groups.append(("geometry",spec))
    for index,row in enumerate(point_rows.to_dict("records"),start=1):
        try:
            values=np.asarray([float(row[k]) for k in POINT_COLS])
        except (TypeError,ValueError,KeyError) as exc:
            raise ValueError(f"Invalid point charge row {index}") from exc
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Point charge row {index} must be finite")
        all_p.append(values[1:][None,:])
        all_q.append(np.array([values[0]*1e-9]))
        groups.append(("point",values[1:][None,:],values[0]))
    if not all_p:
        raise ValueError("Add a distribution or point charge")
    return ChargeElements(np.vstack(all_p),np.concatenate(all_q)),groups


def draw_field(elements,groups,mode,extent,resolution,plane_z):
    x=np.linspace(-extent,extent,resolution)
    y=np.linspace(-extent,extent,resolution)
    X,Y=np.meshgrid(x,y)
    points=np.stack((X,Y,np.full_like(X,plane_z)),axis=-1)
    E=field_at_points(elements,points)
    Ex,Ey=E[...,0],E[...,1]
    mag=np.hypot(Ex,Ey)
    fig,ax=plt.subplots(figsize=(8,7))
    if mode=="Magnitude heatmap":
        im=ax.pcolormesh(X,Y,np.log10(np.where(mag>0,mag,np.nan)),
                         cmap="viridis",shading="auto")
        fig.colorbar(im,ax=ax,label="log10(|E_xy| / (N/C))")
    else:
        safe=np.where(np.isfinite(mag)&(mag>0),mag,np.inf)
        u=np.nan_to_num(Ex/safe)
        v=np.nan_to_num(Ey/safe)
        if mode=="Field lines":
            ax.streamplot(x,y,u,v,density=1.3,color="teal")
        else:
            stride=max(1,resolution//24)
            ax.quiver(X[::stride,::stride],Y[::stride,::stride],
                      u[::stride,::stride],v[::stride,::stride],color="teal")
    for kind,*payload in groups:
        if kind == "geometry":
            render_geometry(ax,payload[0])
        else:
            positions,q=payload
            color="crimson" if q>0 else "royalblue" if q<0 else "gray"
            ax.scatter(positions[:,0],positions[:,1],s=65,c=color,
                       edgecolors="white",linewidths=.5,zorder=7,label="Point")
    ax.set(xlabel="x (m)",ylabel="y (m)",
           title=f"Electrostatic field — XY slice at z={plane_z:g} m")
    ax.set_aspect("equal");ax.set_xlim(-extent,extent);ax.set_ylim(-extent,extent)
    if len(groups)<=8:ax.legend(loc="upper right",fontsize=8)
    return fig


def main():
    st.set_page_config(page_title="Charge Distribution Simulator",layout="wide")
    st.title("Electromagnetic Python Simulator")
    st.caption("v0.3.0 development | prescribed 1D, 2D and 3D charge distributions")
    if "sources" not in st.session_state:st.session_state.sources=[]
    if "source_id" not in st.session_state:st.session_state.source_id=0
    if "points" not in st.session_state:
        st.session_state.points=pd.DataFrame(columns=POINT_COLS)
    with st.sidebar:
        st.header("Field plot")
        mode=st.selectbox("Visualization",["Field lines","Vector arrows","Magnitude heatmap"])
        extent=st.number_input("Plot half-width (m)",min_value=0.1,value=3.0)
        plane_z=st.number_input("Slice z (m)",value=0.0)
        grid=st.slider("Field grid resolution",20,120,60,10)
    st.subheader("Add a continuous distribution")
    choice=st.selectbox("Geometry",list(SHAPES))
    st.caption("1D: C/m · 2D: C/m² · 3D: C/m³. Density is a relative profile when total charge is specified.")
    if st.button("Add selected geometry"):
        spec=DEFAULTS.copy();spec["name"]=choice
        st.session_state.sources.append({"id":st.session_state.source_id,"data":spec})
        st.session_state.source_id+=1
    for i,item in enumerate(list(st.session_state.sources)):
        s=item["data"]
        with st.expander(f"{i+1}. {s['name']}",expanded=True):
            c1,c2,c3=st.columns(3)
            s["cx"]=c1.number_input("Center x (m)",value=float(s["cx"]),key=f"cx{item['id']}")
            s["cy"]=c2.number_input("Center y (m)",value=float(s["cy"]),key=f"cy{item['id']}")
            s["cz"]=c3.number_input("Center z (m)",value=float(s["cz"]),key=f"cz{item['id']}")
            c1,c2,c3=st.columns(3)
            s["nx"]=c1.number_input("Axis x",value=float(s["nx"]),key=f"nx{item['id']}")
            s["ny"]=c2.number_input("Axis y",value=float(s["ny"]),key=f"ny{item['id']}")
            s["nz"]=c3.number_input("Axis z",value=float(s["nz"]),key=f"nz{item['id']}")
            c1,c2,c3=st.columns(3)
            s["radius"]=c1.number_input("Radius (m)",min_value=0.001,value=float(s["radius"]),key=f"r{item['id']}")
            s["length"]=c2.number_input("Length (m)",min_value=0.001,value=float(s["length"]),key=f"l{item['id']}")
            s["width"]=c3.number_input("Width (m)",min_value=0.001,value=float(s["width"]),key=f"w{item['id']}")
            s["q_nc"]=st.number_input("Total charge (nC)",value=float(s["q_nc"]),key=f"q{item['id']}")
            s["density"]=st.text_input("Relative density profile",value=s["density"],key=f"d{item['id']}",
                 help="Allowed: x,y,z,s,theta,h,pi, sin,cos,exp,sqrt,abs and arithmetic. Example: 1 + 0.5*cos(theta)")
            s["resolution"]=st.slider("Geometry resolution",2,30,int(s["resolution"]),key=f"n{item['id']}")
            if st.button("Remove this distribution",key=f"remove{item['id']}"):
                st.session_state.sources=[v for v in st.session_state.sources if v["id"]!=item["id"]]
                st.rerun()
    st.subheader("Optional discrete point charges")
    points=st.data_editor(st.session_state.points,num_rows="dynamic",hide_index=True,
                          key="point_table",use_container_width=True)
    if st.button("Generate electric field",type="primary"):
        try:
            elements,groups=build_sources([v["data"] for v in st.session_state.sources],points)
            if len(elements.charges)>40000:
                raise ValueError("Too many source elements; lower geometry resolution")
            fig=draw_field(elements,groups,mode,extent,grid,plane_z)
        except (ValueError,TypeError,OverflowError,SyntaxError) as exc:
            st.error(f"Cannot generate field: {exc}")
        else:
            st.success(f"Computed field from {len(elements.charges):,} numerical charge elements")
            st.pyplot(fig)
            buf=io.BytesIO();fig.savefig(buf,format="png",dpi=160,bbox_inches="tight")
            st.download_button("Download PNG",buf.getvalue(),"charge_distribution_field.png","image/png")
            plt.close(fig)
    st.caption("Continuous geometries are shown as XY projections. The electric field is evaluated on the selected XY slice; full 3D views are planned for v0.4.0.")

if __name__=="__main__":
    main()
