"""Option geometry for the hip-section split (T-5hh75w, drawings and numbers only).

Every piece is a thin skin around an axis: radius R(s, a) at axial position s and angle a, wall t outward, valid inside a
region mask. Surfaces of revolution (cylinder/cone about the pitch axis, sphere about C) and a vertical-walled plan outline
(hem band) are all this one form. Pieces are defined for the right side; the left is the mirror (x -> -x).

Options (same measurements for each, see hipsec_measure.py):
  O1 diag-pitch : diagonal V seam, moving piece M on the pitch link          (owner's sketch, variant A)
  O2 diag-yaw   : same surfaces and seam, M on the yaw link                   (variant B)
  O3 hem-yaw    : horizontal band seam at the core's lower edge, M on the yaw link
  O4 ring-pitch : seam in the plane x = const about the pitch axis (a circle), M on the pitch link
  O5 sphere-C   : seam on a sphere about C (yaw and pitch axes meet), M cap on the pitch link
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

T_WALL = 2.0          # skin wall, outward of the radius R
LAP = 3.0             # nominal radial tuck of the moving piece's edge under the fixed piece (wall + 1 mm running gap)
X_O = 80.0            # outer end of the hip skins (core is x +-80 at z 271, +-85.6 at the shoulders)
Z_LOW = 198.0         # moving piece stops this high: 5 mm over the thigh shell top (z 193)
A_CORE = np.radians(55.0)   # angle from the top where the skins meet the core wall (z about 240 at x 80)
C_R = np.array([59.0, 2.0, 219.0])


def pitch_R(x, R0=46.0, R1=34.0):
    """Hip drum radius about the pitch axis: R0 at the centre line, R1 at x 80 (2 parameters)."""
    return R0 - (R0 - R1) * (np.clip(np.asarray(x, float), 0, X_O) / X_O) ** 1.5


def a_bot(R):
    """Angle from the top where a skin of radius R about the pitch axis reaches z = Z_LOW."""
    return np.arccos(np.clip(-(219.0 - Z_LOW) / R, -1, 1))


def psi(x, psi_c=np.radians(160.0), psi_o=A_CORE, p=3.4):
    """Diagonal seam: angle from the top of the fixed V's lower edge, psi_c at the centre line to psi_o (the core join) at
    x 80, shaped by (1 - x/80)^p (3 parameters). p = 3.4 keeps the V at or above the pitch axis from x 21 outward, where the
    thigh swings through everything below it; p = 1.6 is the shallow diagonal of the sketch (options S1, S2)."""
    return psi_o + (psi_c - psi_o) * (1 - np.clip(np.asarray(x, float) / X_O, 0, 1)) ** p


@dataclass
class Skin:
    name: str
    link: str                      # owning link of the R-side piece ("torso" = fixed)
    o: np.ndarray                  # axis origin
    es: np.ndarray                 # axis direction (s)
    e1: np.ndarray                 # a = 0 direction
    e2: np.ndarray                 # a = +90 deg direction
    Rfun: Callable                 # (s, a) -> R
    mask: Callable                 # (P, s, a) -> bool
    srange: tuple
    t: float = T_WALL
    grid_cache: dict = field(default_factory=dict)

    def coords(self, P):
        d = np.asarray(P, float) - self.o
        s = d @ self.es
        v1, v2 = d @ self.e1, d @ self.e2
        return s, np.arctan2(v2, v1), np.hypot(v1, v2)

    def slope(self, s, a):
        h = 0.5
        return (self.Rfun(s + h, a) - self.Rfun(s - h, a)) / (2 * h)

    def point(self, s, a, r):
        return (self.o + np.outer(s, self.es) + np.outer(r * np.cos(a), self.e1) + np.outer(r * np.sin(a), self.e2))

    def grid(self, ds=1.0, arc=1.2):
        """Skin inner-surface grid points in the region: P (n,3), s, a, boundary flag, grid index (is, ia)."""
        if "g" in self.grid_cache:
            return self.grid_cache["g"]
        ss = np.arange(self.srange[0], self.srange[1] + 1e-9, ds)
        r_mid = float(np.median(self.Rfun(ss, np.zeros_like(ss))))
        na = int(2 * np.pi * r_mid / arc)
        aa = np.linspace(-np.pi, np.pi, na, endpoint=False)
        S, A = np.meshgrid(ss, aa, indexing="ij")
        R = self.Rfun(S, A)
        P = self.point(S.ravel(), A.ravel(), R.ravel()).reshape(S.shape + (3,))
        M = self.mask(P.reshape(-1, 3), S.ravel(), A.ravel()).reshape(S.shape)
        pad = np.pad(M, ((1, 1), (0, 0)), constant_values=False)
        nb = np.ones_like(M)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                nb &= np.roll(np.roll(pad, di, 0), dj, 1)[1:-1]
        B = M & ~nb
        g = dict(P=P[M], s=S[M], a=A[M], R=R[M], edge=P[B], edge_s=S[B], edge_a=A[B], full=P, mask=M, ds=ds, arc=arc, S=S, A=A, Rfull=R)
        self.grid_cache["g"] = g
        return g


def _frame_pitch():
    return dict(o=np.array([0.0, 2.0, 219.0]), es=np.array([1.0, 0, 0]), e1=np.array([0, 0, 1.0]), e2=np.array([0, -1.0, 0]))


def _frame_C():
    return dict(o=C_R.copy(), es=np.array([1.0, 0, 0]), e1=np.array([0, 0, 1.0]), e2=np.array([0, -1.0, 0]))


def core_outline():
    """Radial outline of the core at z 271 about (0, 2): R(angle) for the right half, from the shell meshes."""
    return None


def build(option, core_pts=None):
    """-> dict(F=Skin fixed, M=Skin moving, notes) for one option."""
    pf = _frame_pitch()
    if option in ("O1", "O2", "S1", "S2"):
        R = lambda s, a: pitch_R(s)
        pp = 1.6 if option.startswith("S") else 3.4
        F = Skin("fixed V", "torso", Rfun=R, srange=(0.0, X_O),
                 mask=lambda P, s, a: (np.abs(a) >= A_CORE) & (np.abs(a) <= psi(s, p=pp)) & (s >= 0) & (s <= X_O), **pf)
        M = Skin("moving piece", "R_pitch_link" if option[1] == "1" else "R_yaw_link", Rfun=R, srange=(0.0, X_O),
                 mask=lambda P, s, a: (np.abs(a) > psi(s, p=pp)) & (np.abs(a) <= a_bot(pitch_R(s))) & (s >= 0) & (s <= X_O), **pf)
        return dict(F=F, M=M, fseam=lambda g: (np.abs(g['edge_a']) > A_CORE + 0.05) & (g['edge_s'] > 0.5) & (g['edge_s'] < X_O - 0.6))
    if option == "O4":
        xs = 20.0
        R = lambda s, a: pitch_R(s)
        F = Skin("fixed barrel", "torso", Rfun=R, srange=(0.0, xs),
                 mask=lambda P, s, a: (np.abs(a) >= A_CORE) & (s >= 0) & (s <= xs), **pf)
        M = Skin("moving drum", "R_pitch_link", Rfun=R, srange=(xs, X_O),
                 mask=lambda P, s, a: (np.abs(a) <= a_bot(pitch_R(s))) & (s > xs) & (s <= X_O), **pf)
        return dict(F=F, M=M, ring=(F, xs))
    if option == "O5":
        rho = 48.0
        fr = _frame_C()
        cut = 24.0

        def Rf(s, a):
            sc = np.where(s < 0, np.maximum(s, -cut), s)
            return np.sqrt(np.maximum(rho ** 2 - np.minimum(sc ** 2, (0.94 * rho) ** 2), 1.0))
        F = Skin("fixed hood", "torso", Rfun=Rf, srange=(-59.0, 0.0),
                 mask=lambda P, s, a: (np.abs(a) >= A_CORE) & (s <= 0), **fr)
        M = Skin("moving cap", "R_pitch_link", Rfun=Rf, srange=(0.0, 0.94 * rho),
                 mask=lambda P, s, a: (np.abs(a) <= a_bot(Rf(s, a))) & (s > 0), **fr)
        return dict(F=F, M=M, ring=(F, 0.0))
    if option == "O3":
        zh, xk = 250.0, 16.0
        # plan outline of the core at z 271 as a radial function about (0, 2), from the shell meshes
        ang, rr = core_pts
        Rf = lambda s, a: np.interp(a, ang, rr)
        fr = dict(o=np.array([0.0, 2.0, 0.0]), es=np.array([0, 0, 1.0]), e1=np.array([1.0, 0, 0]), e2=np.array([0, -1.0, 0]))
        # a = 0 -> +x (right), a = +90 -> front (-y)
        right = lambda a: np.abs(a) <= np.pi / 2
        F = Skin("fixed hem", "torso", Rfun=Rf, srange=(190.0, 271.0),
                 mask=lambda P, s, a: right(a) & (((s >= zh) & (s <= 271.0)) | ((P[:, 0] < xk) & (s >= 190.0))), **fr)
        M = Skin("moving pod", "R_yaw_link", Rfun=Rf, srange=(Z_LOW, zh),
                 mask=lambda P, s, a: right(a) & (s >= Z_LOW) & (s < zh) & (P[:, 0] >= xk), **fr)
        return dict(F=F, M=M)
    raise KeyError(option)


OPTIONS = {
    "O1": "Diagonal V (steep, clears the thigh swing), moving piece on the pitch link",
    "O2": "Diagonal V (steep, clears the thigh swing), moving piece on the yaw link",
    "O3": "Horizontal band at the core hem, moving pod on the yaw link",
    "O4": "Ring seam x = 20 about the pitch axis, drum on the pitch link",
    "O5": "Sphere about C, cap on the pitch link",
    "O6": "D-12 nested: moving piece on the yaw link, seams about the yaw axis (cylinder), lower skin about the pitch axis, slits for the connector",
    "O7": "Same nesting, V look kept: below the cells (z < 209) the keel edge is a cone about the yaw axis widening toward the crotch",
    "S1": "Diagonal V as sketched (shallow, dips below the pitch axis), moving piece on the pitch link  [numbers only]",
    "S2": "Diagonal V as sketched (shallow), moving piece on the yaw link  [numbers only]",
}
