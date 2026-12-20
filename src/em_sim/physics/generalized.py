"""Generic numerical Coulomb sources: geometry, density, quadrature weights.

A geometry sampler produces (positions, measure weights, local coordinates).
Densities are evaluated safely using a restricted arithmetic expression grammar.
"""
from dataclasses import dataclass
import ast
import numpy as np
from em_sim.physics import K_E

@dataclass(frozen=True)
class ChargeElements:
    positions: np.ndarray
    charges: np.ndarray

    def __post_init__(self):
        p = np.asarray(self.positions, dtype=float)
        q = np.asarray(self.charges, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or q.shape != (len(p),):
            raise ValueError("positions must be (N,3), charges must be (N,)")
        if not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)):
            raise ValueError("charge elements must be finite")
        object.__setattr__(self, "positions", p)
        object.__setattr__(self, "charges", q)

_ALLOWED_FUNCS = {"sin": np.sin, "cos": np.cos, "exp": np.exp,
                  "sqrt": np.sqrt, "abs": np.abs}
_ALLOWED_BIN = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
                ast.Div: np.divide, ast.Pow: np.power}
_ALLOWED_UNARY = {ast.UAdd: lambda x:x, ast.USub: np.negative}

def density_values(expression, coordinates):
    """Safely evaluate a restricted NumPy arithmetic expression (no eval/calls to Python)."""
    names = {**coordinates, "pi": np.pi}
    tree = ast.parse(expression, mode="eval")
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN:
            return _ALLOWED_BIN[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            return _ALLOWED_UNARY[type(node.op)](visit(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS and len(node.args)==1 and not node.keywords:
            return _ALLOWED_FUNCS[node.func.id](visit(node.args[0]))
        raise ValueError("Unsupported density expression")
    with np.errstate(all="ignore"):
        result = np.asarray(visit(tree), dtype=float)
    n = len(next(iter(coordinates.values())))
    try:
        result = np.broadcast_to(result, (n,)).copy()
    except ValueError as exc:
        raise ValueError("density expression must return one value per sample") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError("density must be finite everywhere")
    return result

def _frame(normal):
    n = np.asarray(normal, dtype=float)
    if n.shape != (3,) or not np.all(np.isfinite(n)) or np.linalg.norm(n) == 0:
        raise ValueError("normal must be a nonzero finite 3D vector")
    n = n / np.linalg.norm(n)
    helper = np.eye(3)[np.argmin(np.abs(n))]
    u = np.cross(n, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n

def sample_geometry(shape, *, center=(0,0,0), normal=(0,0,1),
                    radius=1.0, length=2.0, width=2.0, resolution=12):
    """Sample common 1D/2D/3D geometries with length/area/volume weights.

    Returns positions (N,3), measure weights (N,), and coordinate arrays.
    Coordinates x,y,z are global; s,theta,h are local cylindrical/spherical
    coordinates (s=radial distance, h=axial coordinate).
    """
    if type(resolution) is not int or not 2 <= resolution <= 60:
        raise ValueError("resolution must be an integer from 2 to 60")
    c = np.asarray(center, dtype=float)
    if c.shape != (3,) or not np.all(np.isfinite(c)):
        raise ValueError("center must have three finite coordinates")
    if not np.all(np.isfinite([radius,length,width])) or min(radius,length,width) <= 0:
        raise ValueError("radius, length and width must be positive and finite")
    u,v,n = _frame(normal)
    m = resolution
    if shape == "line":
        h = ((np.arange(m)+.5)/m-.5)*length
        offsets = h[:,None]*n
        weights = np.full(m,length/m)
        s = np.zeros(m); theta=np.zeros(m)
    elif shape == "ring":
        theta = 2*np.pi*(np.arange(m)+.5)/m
        s = np.full(m,radius); h=np.zeros(m)
        offsets = radius*(np.cos(theta)[:,None]*u+np.sin(theta)[:,None]*v)
        weights = np.full(m,2*np.pi*radius/m)
    elif shape in ("disk","cylindrical_shell","solid_cylinder","spherical_shell","solid_sphere","rectangle"):
        if shape == "rectangle":
            a,b=np.meshgrid(((np.arange(m)+.5)/m-.5)*length,((np.arange(m)+.5)/m-.5)*width,indexing="ij")
            offsets=a.ravel()[:,None]*u+b.ravel()[:,None]*v
            weights=np.full(m*m,length*width/(m*m))
            s=np.hypot(a.ravel(),b.ravel());theta=np.arctan2(b.ravel(),a.ravel());h=np.zeros(m*m)
        elif shape in ("disk","cylindrical_shell","solid_cylinder"):
            theta_1=2*np.pi*(np.arange(m)+.5)/m
            if shape == "cylindrical_shell":
                th,hh=np.meshgrid(theta_1,((np.arange(m)+.5)/m-.5)*length,indexing="ij")
                theta=th.ravel();h=hh.ravel();s=np.full(len(h),radius)
                weights=np.full(len(h),2*np.pi*radius*length/(m*m))
            else:
                # Equal-area annuli: radial midpoint in squared radius.
                radial=radius*np.sqrt((np.arange(m)+.5)/m)
                if shape=="disk":
                    rr,th=np.meshgrid(radial,theta_1,indexing="ij")
                    s=rr.ravel();theta=th.ravel();h=np.zeros(len(s))
                    weights=np.full(len(s),np.pi*radius**2/(m*m))
                else:
                    rr,th,hh=np.meshgrid(radial,theta_1,((np.arange(m)+.5)/m-.5)*length,indexing="ij")
                    s=rr.ravel();theta=th.ravel();h=hh.ravel()
                    weights=np.full(len(s),np.pi*radius**2*length/(m**3))
            offsets=s[:,None]*(np.cos(theta)[:,None]*u+np.sin(theta)[:,None]*v)+h[:,None]*n
        else:
            # Equal area in cos(polar angle); equal volume in radius^3.
            az=2*np.pi*(np.arange(m)+.5)/m
            mu=-1+2*(np.arange(m)+.5)/m
            radial=np.array([radius]) if shape=="spherical_shell" else radius*((np.arange(m)+.5)/m)**(1/3)
            rr,mm,aa=np.meshgrid(radial,mu,az,indexing="ij")
            s=rr.ravel();theta=aa.ravel();h=s*mm.ravel()
            transverse=s*np.sqrt(1-mm.ravel()**2)
            offsets=transverse[:,None]*(np.cos(theta)[:,None]*u+np.sin(theta)[:,None]*v)+h[:,None]*n
            measure=4*np.pi*radius**2 if shape=="spherical_shell" else 4*np.pi*radius**3/3
            weights=np.full(len(s),measure/len(s))
    else:
        raise ValueError("unknown geometry")
    positions=c+offsets
    coords={"x":positions[:,0],"y":positions[:,1],"z":positions[:,2],
            "s":s,"theta":theta,"h":h}
    return positions,weights,coords

def make_distribution(shape, *, density="1", total_charge=None, **geometry):
    """Construct weighted charge elements from a preset geometry and density.

    If total_charge is specified, density is treated as a relative profile
    and normalized to that signed total. Otherwise density is in SI units:
    C/m, C/m^2, or C/m^3 according to geometry.
    """
    positions,weights,coords=sample_geometry(shape,**geometry)
    values=density_values(density,coords)
    charges=values*weights
    if total_charge is not None:
        q=float(total_charge)
        if not np.isfinite(q):
            raise ValueError("total charge must be finite")
        norm=np.sum(charges)
        if not np.isfinite(norm) or abs(norm) <= np.finfo(float).tiny:
            raise ValueError("density profile has zero net integral; cannot normalize to total charge")
        charges=charges*(q/norm)
    return ChargeElements(positions,charges)

def field_at_points(elements, points, *, chunk_size=256):
    """Vectorized 3D Coulomb sum with observation batching to limit memory."""
    p=np.asarray(points,dtype=float)
    if p.shape[-1:]!=(3,) or not np.all(np.isfinite(p)):
        raise ValueError("points must have last dimension 3 and be finite")
    if type(chunk_size) is not int or chunk_size<1:
        raise ValueError("chunk_size must be positive integer")
    shape=p.shape
    flat=p.reshape(-1,3)
    result=np.zeros_like(flat)
    sources=elements.positions
    q=elements.charges
    for start in range(0,len(flat),chunk_size):
        block=flat[start:start+chunk_size]
        total=np.zeros_like(block)
        # Chunk sources too, avoiding unbounded memory for dense distributions.
        for j in range(0,len(q),chunk_size):
            src=sources[j:j+chunk_size]
            dq=q[j:j+chunk_size]
            delta=block[:,None,:]-src[None,:,:]
            r2=np.sum(delta*delta,axis=2)
            singular=(r2==0)&(dq[None,:]!=0)
            with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
                factor=np.where(r2>0,K_E*dq[None,:]/(r2*np.sqrt(r2)),0)
                contribution=np.sum(delta*factor[:,:,None],axis=1)
            total+=contribution
            total[np.any(singular,axis=1)]=np.nan
        result[start:start+len(block)]=total
    return result.reshape(shape)
