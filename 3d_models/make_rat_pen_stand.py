"""Pen stand: a sitting rat holding a pen like a staff in its right paw.

The pen drops in from above through the closed fingers and rests in a socket
in the base, so the base carries its weight and the paw only steadies it. One
bore, 'pen_d' + clearance wide, runs through both, so everything along the
pen's path is guaranteed clear.

The rat is an implicit surface built with the primitives of make_rat_lever.py;
base and bore are manifold3d solids. Units are mm, z up, base top at z = 0,
the rat faces +x and its right side is -y.

Needs numpy + scipy + scikit-image + manifold3d (the GuideArrayDesigner venv has them):
    python make_rat_pen_stand.py [--pen-d 11] [--step 0.3] -> rat_pen_stand.stl
"""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from manifold3d import Manifold, Mesh
from scipy.interpolate import CubicSpline
from skimage.measure import marching_cubes

from make_rat_lever import capsule, ellipsoid, smin, write_stl

HERE = Path(__file__).resolve().parent

# ---- layout (mm) ----
BASE_C, BASE_R, BASE_T = (2.0, 0.0), (43.0, 35.5), 9.0
PEN_FOOT = np.array([22.0, -21.5, 0.0])  # pen axis where it crosses the base top
PEN_AX = np.array([0.0, -0.09, 1.0]) / np.linalg.norm([0.0, -0.09, 1.0])  # leans away from the head
SOCKET_DEPTH = 6.5  # below the base top; the collar adds COLLAR_H of grip
COLLAR_H = 5.0
GRIP_Z = 41.0  # height of the paw on the pen


def smax(a, b, k):
    return -smin(-a, -b, k)


def tube(P, pts, r0, r1, n=30):
    """Even tube along a spline through pts, tapering r0 -> r1 (no bulges at the joints)."""
    pts = np.asarray(pts, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = np.linspace(0, 1, n + 1)
    q, r = CubicSpline(s / s[-1], pts)(t), r0 + (r1 - r0) * t
    d = capsule(P, q[0], q[1], r[0], r[1])
    for i in range(1, n):
        d = np.minimum(d, capsule(P, q[i], q[i + 1], r[i], r[i + 1]))
    return d


def pen_point(z):
    return PEN_FOOT + PEN_AX * (z / PEN_AX[2])


def rat_sdf(P, bore_r):
    # torso: pear-shaped, haunches to chest to neck
    d = ellipsoid(P, (-3, 0, 17), (21, 17, 17), (0.12, 0, 1))
    d = smin(d, ellipsoid(P, (2, 0, 39), (18, 12.5, 12), (0.15, 0, 1)), 8)
    d = smin(d, ellipsoid(P, (5, 0, 53), (10, 9.5, 9.5), (0.3, 0, 1)), 5)

    # head: skull, cheeks, tapering snout
    d = smin(d, ellipsoid(P, (8, 0, 65), (14, 10.8, 10.8), (1, 0, -0.2)), 4)
    d = smin(d, capsule(P, (14, 0, 63), (29.5, 0, 58.5), 8.2, 3.9), 4)
    for s in (-1, 1):
        d = smin(d, ellipsoid(P, (25.5, s * 2.6, 57.3), (4.6, 3.0, 3.0), (1, 0, -0.3)), 1.5)  # whisker pads
        # ears: thick discs with a scooped front
        n = (1, s * 0.45, 0.15)
        ear = ellipsoid(P, (1.5, s * 11.0, 74.8), (2.0, 6.3, 7.0), n)
        scoop = ellipsoid(P, (3.9, s * 11.9, 75.4), (2.7, 4.4, 5.0), n)
        d = smin(d, smax(ear, -scoop, 0.8), 1.8)
        # eyes: beads sunk into the head with a crisp edge
        d = np.minimum(d, ellipsoid(P, (17.0, s * 7.9, 67.0), (2.7, 2.2, 2.5), (1, -s * 0.35, -0.2)))
        # two incisors under the snout
        d = smin(d, ellipsoid(P, (28.4, s * 0.8, 54.3), (2.0, 0.95, 0.8), (0.1, 0, 1)), 0.15)
    d = smin(d, ellipsoid(P, (32.6, 0, 59.6), (2.2, 2.7, 2.0)), 0.5)  # nose

    for s in (-1, 1):
        # hind legs: thigh, long foot, four toes
        d = smin(d, ellipsoid(P, (4, s * 13.0, 13.5), (14.5, 6.5, 12), (1, 0, 0.35)), 3)
        d = smin(d, ellipsoid(P, (15, s * 10.0, 2.4), (13, 4.0, 3.0)), 2)
        for j in range(4):
            o = j - 1.5
            d = smin(d, capsule(P, (24, s * 10 + o * 1.9, 1.8),
                                (30.5 - abs(o) * 1.3, s * 10 + o * 2.4, 1.3), 1.45, 1.1), 0.5)

    # left arm: paw resting on the belly
    d = smin(d, capsule(P, (4, 10, 47), (9, 16.5, 35), 5.2, 4.0), 3)
    d = smin(d, capsule(P, (9, 16.5, 35), (16.5, 6.5, 33), 3.9, 2.9), 1.5)
    for j in range(4):
        z = 35.6 - 1.9 * j
        d = smin(d, capsule(P, (17, 5.5, z), (17.4 - 0.2 * j, 0.2 + abs(j - 1.5) * 0.6, z - 0.8), 1.35, 1.1), 0.5)

    # right arm: out to the pen
    grip = pen_point(GRIP_Z)
    palm = grip + np.array([-bore_r - 1.9, 1.2, 0])
    elbow = (7, -20.5, 33)
    d = smin(d, capsule(P, (4, -10, 47), elbow, 5.2, 4.0), 3)
    d = smin(d, capsule(P, elbow, palm - np.array([1.0, 0, 1.0]), 3.9, 3.4), 1.5)

    # gripping paw: fingers are arcs round the pen axis (angle 0 = +x, 180 = palm)
    ex = np.cross([0, 1, 0], PEN_AX)
    ex /= np.linalg.norm(ex)
    ey = np.cross(PEN_AX, ex)
    R = bore_r + 1.3  # finger centreline; the bore trims the inside flat

    def arc(a0, a1, h, n=12, lift=0.0):
        t = np.linspace(0, 1, n + 1)
        a = np.radians(a0 + (a1 - a0) * t)
        return [grip + R * (math.cos(x) * ex + math.sin(x) * ey) + (h + lift * u) * PEN_AX for x, u in zip(a, t)]

    paw = ellipsoid(P, palm, (7.4, 5.0, 3.2), PEN_AX)
    for j in range(4):
        h = 6.3 - 3.8 * j
        paw = smin(paw, tube(P, arc(185, (338, 350, 346, 328)[j], h, lift=-1.0), 2.2, 1.6, 16), 0.4)
    paw = smin(paw, tube(P, arc(165, 62, 1.5, lift=3.5), 2.3, 1.7, 14), 0.5)  # thumb
    d = smin(d, paw, 1.2)

    # tail: leaves the rump and curls round the left side, sunk into the base
    # (centreline well below its radius) so no thin gap is left underneath
    tail = [(-17, 0, 7), (-25, 3, 2.6), (-30, 10, 1.6), (-28, 19, 1.3), (-19, 25.5, 1.1),
            (-7, 28.5, 0.9), (6, 28.5, 0.7), (17, 26, 0.5), (25, 21, 0.4)]
    return smin(d, tube(P, tail, 4.0, 1.3, 36), 2.5)


def rat_mesh(step, bore_r):
    lo, hi = np.array([-38.0, -42.0, -2.0]), np.array([40.0, 34.0, 89.0])
    ax = [np.arange(lo[i], hi[i] + step, step, dtype=np.float32) for i in range(3)]
    vol = np.empty([len(a) for a in ax], np.float32)
    X, Y = np.meshgrid(ax[0], ax[1], indexing="ij")

    def fill(k):
        vol[:, :, k] = rat_sdf(np.stack([X, Y, np.full_like(X, ax[2][k])], -1), bore_r)

    with ThreadPoolExecutor(6) as ex:  # numpy releases the GIL
        list(ex.map(fill, range(len(ax[2]))))
    # close the surface where the feet and haunches run through the grid floor
    vol = np.pad(vol, 1, constant_values=5.0)
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(step,) * 3)
    v = (v + lo - step).astype(np.float32)
    m = Manifold(Mesh(vert_properties=v, tri_verts=f.astype(np.uint32)))
    if m.status().name != "NoError" or m.volume() <= 0:
        m = Manifold(Mesh(vert_properties=v, tri_verts=f[:, ::-1].astype(np.uint32)))
    assert m.status().name == "NoError", m.status()
    return m


def along_pen(m):
    """Place a solid built on +z onto the pen axis, z = 0 at the base top."""
    return m.rotate((math.degrees(math.atan2(-PEN_AX[1], PEN_AX[2])), 0, 0)).translate(tuple(PEN_FOOT))


def base():
    ch = 1.5  # chamfered top and bottom rims
    layers = [(-BASE_T, 0.8, 0.8), (-BASE_T + 0.8, 0, BASE_T - 0.8 - ch), (-ch, 0, ch)]
    b = Manifold()
    for (z, inset, h), end in zip(layers, (0, 0, ch)):
        r0, r1 = 1 - inset / BASE_R[1], 1 - end / BASE_R[1]
        b += Manifold.cylinder(h, r0, r1, 160).scale((*BASE_R, 1)).translate((*BASE_C, z))
    return b


def build(pen_d, clearance, step):
    bore_r = (pen_d + clearance) / 2
    collar = along_pen(Manifold.cylinder(COLLAR_H + 2, bore_r + 3.2, bore_r + 2.0, 96).translate((0, 0, -2)))
    # straight bore with a conical floor that centres the pen's tip
    bore = Manifold.cylinder(200, bore_r, bore_r, 96).translate((0, 0, -SOCKET_DEPTH + 2.5))
    bore += Manifold.cylinder(2.5, 1.5, bore_r, 96).translate((0, 0, -SOCKET_DEPTH))
    m = rat_mesh(step, bore_r) + base() + collar - along_pen(bore)
    return m.simplify(0.01)  # merge flat slivers left by the booleans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pen-d", type=float, default=11.0, help="widest pen that should fit, mm")
    ap.add_argument("--clearance", type=float, default=0.8, help="added to the pen diameter, mm")
    ap.add_argument("--step", type=float, default=0.3, help="marching-cubes grid step, mm")
    ap.add_argument("--out", default=str(HERE / "rat_pen_stand.stl"))
    a = ap.parse_args()

    m = build(a.pen_d, a.clearance, a.step)
    pen = along_pen(Manifold.cylinder(145, a.pen_d / 2, a.pen_d / 2, 96).translate((0, 0, -SOCKET_DEPTH + 2.5)))
    parts = [p for p in m.decompose() if p.volume() > 1e-3]
    print("pen overlap mm3:", round((m ^ pen).volume(), 3), "| solid bodies:", len(parts))
    assert len(parts) == 1, [p.volume() for p in parts]

    # Tipping check: centre of mass (resin 1.15 g/cm3, 15 g pen) against the base edge.
    mesh = m.to_mesh()
    t = np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)].astype(float)
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6
    com = (t.sum(1) / 4 * vol[:, None]).sum(0) / vol.sum()
    g = m.volume() / 1000 * 1.15
    tot = (com * g + pen_point(66) * 15) / (g + 15)
    print(f"mass {g:.0f} g, centre of mass with pen {tot.round(1)}, base y half-width {BASE_R[1]}")

    m = m.translate((0, 0, BASE_T))
    n = write_stl(m, a.out)
    b = m.bounding_box()
    print(f"{a.out}: {n} triangles, volume {m.volume() / 1000:.1f} cm3, "
          f"size {b[3] - b[0]:.1f} x {b[4] - b[1]:.1f} x {b[5] - b[2]:.1f} mm")


if __name__ == "__main__":
    main()
