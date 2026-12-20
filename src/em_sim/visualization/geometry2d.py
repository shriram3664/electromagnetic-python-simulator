"""Render ideal charge geometry independently from Coulomb quadrature nodes.

All drawings are XY projections. A projected solid is not a slice intersection.
"""
import numpy as np
from matplotlib.patches import Polygon, Circle

def _frame(axis):
    n=np.asarray(axis,dtype=float)
    n=n/np.linalg.norm(n)
    helper=np.eye(3)[np.argmin(np.abs(n))]
    u=np.cross(n,helper);u/=np.linalg.norm(u)
    return u,np.cross(n,u),n

def _curve(c,u,v,r,count=256):
    t=np.linspace(0,2*np.pi,count)
    return c[None,:]+r*(np.cos(t)[:,None]*u+np.sin(t)[:,None]*v)

def render_geometry(ax,spec,*,label=None):
    """Draw smooth XY projection of a specified continuous geometry."""
    name=spec["name"]
    c=np.array([spec["cx"],spec["cy"],spec["cz"]],dtype=float)
    u,v,n=_frame([spec["nx"],spec["ny"],spec["nz"]])
    r=float(spec["radius"]);length=float(spec["length"]);width=float(spec["width"])
    color="crimson" if spec["q_nc"]>0 else "royalblue" if spec["q_nc"]<0 else "gray"
    kw=dict(color=color,zorder=6,label=label or name)
    if name=="Line":
        a=c-n*length/2;b=c+n*length/2
        ax.plot([a[0],b[0]],[a[1],b[1]],linewidth=4,solid_capstyle="round",**kw)
    elif name=="Ring":
        p=_curve(c,u,v,r)
        ax.plot(p[:,0],p[:,1],linewidth=3,**kw)
    elif name=="Disk":
        p=_curve(c,u,v,r)
        ax.fill(p[:,0],p[:,1],color=color,alpha=.18,zorder=5)
        ax.plot(p[:,0],p[:,1],linewidth=2,**kw)
    elif name=="Rectangular sheet":
        corners=np.array([c+a*length*u/2+b*width*v/2 for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        ax.add_patch(Polygon(corners[:,:2],closed=True,facecolor=color,alpha=.18,zorder=5))
        outline=np.vstack((corners,corners[0]))
        ax.plot(outline[:,0],outline[:,1],linewidth=2,**kw)
    elif name in ("Cylindrical shell","Solid cylinder"):
        a=c-n*length/2;b=c+n*length/2
        pa=_curve(a,u,v,r);pb=_curve(b,u,v,r)
        # The projected lateral silhouette is the convex hull of the two end rings.
        from matplotlib.patches import Polygon as Poly
        from scipy.spatial import ConvexHull
        all_xy=np.vstack((pa[:,:2],pb[:,:2]))
        hull=ConvexHull(all_xy,qhull_options="QJ")
        ax.add_patch(Poly(all_xy[hull.vertices],facecolor=color,alpha=.10,edgecolor="none",zorder=4))
        ax.plot(pa[:,0],pa[:,1],linewidth=2,**kw)
        ax.plot(pb[:,0],pb[:,1],linewidth=2,color=color,zorder=6)
    elif name in ("Spherical shell","Solid sphere"):
        # Orthographic projection of a sphere is a disk.
        ax.add_patch(Circle(c[:2],r,facecolor=color,alpha=.10,
                            edgecolor=color,linewidth=2,zorder=5,label=label or name))
    else:
        raise ValueError(f"Unsupported geometry: {name}")
